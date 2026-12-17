using System.Collections.Generic;
using System.IO;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEngine;

/// <summary>
/// Gives the virtual patient (CC_Avatar2, exported with visemes only and a 37-bone body rig) the
/// Character Creator face and finger rig of Reallusion's Neutral_M base character.
///
/// <para>Neutral_M is built on the same CC3+ base mesh as the patient: same 28,092 triangles and
/// the same six material groups, and every patient vertex has a Neutral_M vertex with exactly the
/// same UV in the same group. So nothing is approximated — vertices are paired by UV and:</para>
/// <list type="bullet">
///   <item>Expression shapes (Eye_Blink, Brow_*, Mouth_*, Jaw_Open, eye-look lid followers, ...) are
///         copied per vertex, the way CC applies morphs to any character on that base. Shapes the
///         patient already has (its visemes and head-turn correctives) are kept.</item>
///   <item>Face bones (FacialBone, JawRoot, UpperJaw, eyes, teeth, tongue) and finger bones are added
///         to the patient prefab's skeleton. Each is placed by fitting a similarity transform from the
///         Neutral_M vertices it drives to the paired patient vertices, which also carries the
///         fingers from Neutral_M's A-pose into the patient's T-pose bind.</item>
///   <item>Skin weights are copied where Neutral_M weights a vertex to one of those bones (face,
///         hands) plus the eyeballs, teeth and tongue. The rest of the body keeps its own weights,
///         so the clothes, which are skinned to the original 37 bones, still fit. Neutral_M bones
///         the patient doesn't get (twist, share, breast) fold into their nearest patient ancestor.</item>
///   <item>Brow cards (separate hair meshes) take the expression shapes of the patient's own
///         forehead skin under them.</item>
/// </list>
/// <para>CC4's Jaw_Open is mostly a JawRoot rotation and the morph a corrective; the jaw and eyes are
/// driven at runtime by <see cref="VirtualPatientBehaviour"/>.</para>
/// <para>Writes new mesh assets (the FBX is untouched) and edits the patient prefab. Re-runnable:
/// it rebuilds from the patient's original meshes, reuses the bones it added, and overwrites its
/// output in place so GUIDs stay stable.</para>
/// </summary>
internal static class VirtualPatientFaceTransfer
{
    private const string SourceModel = "Assets/Avatars/CC_Base/Neutral_M.Fbx";
    private const string TargetPrefab = "Assets/Avatars/Prefabs/CC_Avatar2_Baked.prefab";
    private const string TargetModel = "Assets/Avatars/CC_Avatar2.Fbx";
    private const string TargetMeshFolder = "Assets/Avatars/Meshes/CC_Avatar2";
    private const string OutputFolder = TargetMeshFolder + "/Face";
    private const string Body = "CC_Base_Body", Eye = "CC_Base_Eye", Teeth = "CC_Base_Teeth", Tongue = "CC_Base_Tongue";
    private static readonly string[] BrowRenderers = { "Male_Brow_2", "Male_Brow_2_Extracted0" };

    // Bones the patient gains: the face rig and the fingers. (Toes such as CC_Base_L_MidToe1 it has.)
    private static readonly Regex AddedBone = new Regex(
        @"^CC_Base_(FacialBone|JawRoot|UpperJaw|Teeth0\d|Tongue0\d|[LR]_Eye|[LR]_(Thumb|Index|Mid|Ring|Pinky)\d)$");

    private const float FitMinWeight = 0.3f;      // vertices a bone drives at least this much place it
    private const float CardFull = 0.004f, CardZero = 0.012f;  // brow cards: full shape ≤ 4 mm off the skin
    private const float MinShapeDelta = 1e-4f;    // drop shapes that move nothing (0.1 mm)
    private const float ShapeNoise = 2e-5f;       // per-vertex deltas below 0.02 mm are dropped

    [MenuItem("Tools/Virtual Patient/Transfer CC Face Rig (Neutral_M)")]
    public static void TransferFromMenu() => Debug.Log(Transfer());

    public static string Transfer()
    {
        var source = AssetDatabase.LoadAssetAtPath<GameObject>(SourceModel);
        var model = AssetDatabase.LoadAssetAtPath<GameObject>(TargetModel);
        if (source == null || model == null) return $"[VPFace] Missing {SourceModel} or {TargetModel}.";
        GameObject target = PrefabUtility.LoadPrefabContents(TargetPrefab);
        var log = new System.Text.StringBuilder();
        try
        {
            Directory.CreateDirectory(OutputFolder);
            Dictionary<string, Transform> tgtBones = Names(target);
            Dictionary<string, Transform> srcBones = Names(source);

            // Always build from the patient's own meshes and bone lists, not a previous run's output.
            foreach (SkinnedMeshRenderer r in target.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                SkinnedMeshRenderer original = FindRenderer(model, r.name);
                r.sharedMesh = OriginalMesh(r.sharedMesh);
                if (original != null && original.sharedMesh == r.sharedMesh)
                    r.bones = System.Array.ConvertAll(original.bones, b => b != null && tgtBones.TryGetValue(b.name, out Transform t) ? t : null);
            }

            // ── Pair the meshes vertex for vertex ──
            var pairs = new List<MeshPair>();
            foreach (string name in new[] { Body, Eye, Teeth, Tongue })
            {
                var pair = new MeshPair(FindRenderer(source, name), FindRenderer(target, name), source.transform, target.transform);
                if (!pair.Valid) { log.AppendLine($"{name}: missing on one side, skipped"); continue; }
                log.AppendLine($"{name}: {pair.target.sharedMesh.vertexCount} patient vertices paired by UV ({pair.Unmatched} by nearest UV)");
                pairs.Add(pair);
            }
            MeshPair body = pairs.Find(p => p.target.name == Body);
            if (body == null) return "[VPFace] No CC_Base_Body pair.";

            // ── Bind matrices (root space). Neutral_M's rest pose is its bind pose. ──
            var srcBind = new Dictionary<string, Matrix4x4>();
            foreach (var kv in srcBones) srcBind[kv.Key] = source.transform.worldToLocalMatrix * kv.Value.localToWorldMatrix;
            Dictionary<string, Matrix4x4> tgtBind = BindMatrices(body.target, target.transform);

            // ── Bones to add, parents first ──
            var added = new List<string>();
            // Walk up from every skinned Neutral_M bone to the patient's original rig, collecting the
            // face and finger bones on the way (FacialBone and UpperJaw drive nothing themselves).
            foreach (MeshPair p in pairs)
                foreach (Transform b in p.source.bones)
                    for (Transform t = b; t != null && !tgtBind.ContainsKey(t.name); t = t.parent)
                        if (AddedBone.IsMatch(t.name) && !added.Contains(t.name)) added.Add(t.name);
            added.Sort((a, b) => Depth(srcBones[a]).CompareTo(Depth(srcBones[b])));

            // ── Fit each added bone: similarity from the Neutral_M vertices it drives to their pairs ──
            var fit = new Dictionary<string, Matrix4x4>();
            foreach (string name in added)
            {
                Transform src = srcBones[name];
                if (!TryFit(pairs, name, out Matrix4x4 m))
                {
                    // Bones that drive nothing (FacialBone, UpperJaw) ride their parent's fit.
                    m = fit.TryGetValue(src.parent.name, out Matrix4x4 pm) ? pm : FitOfExisting(src.parent.name, srcBind, tgtBind);
                }
                fit[name] = m;
                Matrix4x4 s = srcBind[name];
                tgtBind[name] = Matrix4x4.TRS(m.MultiplyPoint3x4(s.GetColumn(3)), m.rotation * s.rotation, Vector3.one);
            }

            // ── Create / reuse the bone transforms ──
            foreach (string name in added)
            {
                string parentName = srcBones[name].parent.name;
                if (!tgtBones.TryGetValue(parentName, out Transform parent) || !tgtBind.ContainsKey(parentName))
                {
                    log.AppendLine($"{name}: parent {parentName} missing on the patient, skipped");
                    continue;
                }
                if (!tgtBones.TryGetValue(name, out Transform bone))
                {
                    bone = new GameObject(name).transform;
                    tgtBones[name] = bone;
                }
                bone.SetParent(parent, false);
                // Relative to the parent's bind, so the bone sits right whatever pose the parent is in.
                Matrix4x4 local = tgtBind[parentName].inverse * tgtBind[name];
                bone.localPosition = local.GetColumn(3);
                bone.localRotation = local.rotation;
                bone.localScale = Vector3.one;
            }
            log.AppendLine($"Bones: {added.Count} added ({string.Join(", ", added.ConvertAll(n => n.Replace("CC_Base_", "")))})");

            // ── Skin weights + expression shapes, per paired mesh ──
            var existing = new HashSet<string>();
            for (int s = 0; s < body.target.sharedMesh.blendShapeCount; s++) existing.Add(body.target.sharedMesh.GetBlendShapeName(s));
            foreach (MeshPair p in pairs)
            {
                bool isBody = p == body;
                Mesh mesh = Object.Instantiate(p.target.sharedMesh);
                mesh.name = p.target.sharedMesh.name + "_Face";
                int reweighted = Reweight(p, mesh, srcBones, tgtBones, tgtBind, wholeMesh: !isBody);
                int shapes = isBody ? CopyShapes(p, mesh, existing) : 0;
                p.target.sharedMesh = Save(mesh, mesh.name);
                log.AppendLine($"{p.target.name}: {reweighted} vertices re-weighted" + (isBody ? $", +{shapes} expression shapes" : ""));
            }

            // ── Brow cards follow the patient's own forehead ──
            var skin = new Surface(body.TargetPositions, HeadTriangles(body.target));
            foreach (string name in BrowRenderers)
            {
                SkinnedMeshRenderer r = FindRenderer(target, name);
                if (r == null) continue;
                Mesh faced = CardShapes(r, target.transform, body.target, skin, existing, out int added2);
                r.sharedMesh = Save(faced, faced.name);
                log.AppendLine($"{name}: +{added2} shapes from the skin under it");
            }

            PrefabUtility.SaveAsPrefabAsset(target, TargetPrefab);
            AssetDatabase.SaveAssets();
            ReloadSavedMeshes();
            return "[VPFace] Transferred the Neutral_M face rig to the virtual patient.\n" + log;
        }
        finally
        {
            PrefabUtility.UnloadPrefabContents(target);
        }
    }

    // ── Pairing ─────────────────────────────────────────────

    /// <summary>A patient mesh and its Neutral_M counterpart, vertices paired by (material group, UV).</summary>
    private sealed class MeshPair
    {
        public readonly SkinnedMeshRenderer source, target;
        public readonly int[] map;              // patient vertex → Neutral_M vertex
        public readonly Matrix4x4 sourceToRoot, targetToRoot;
        public int Unmatched { get; }

        public bool Valid => map != null;

        public MeshPair(SkinnedMeshRenderer source, SkinnedMeshRenderer target, Transform sourceRoot, Transform targetRoot)
        {
            this.source = source;
            this.target = target;
            if (source == null || target == null || source.sharedMesh == null || target.sharedMesh == null) return;
            sourceToRoot = sourceRoot.worldToLocalMatrix * source.transform.localToWorldMatrix;
            targetToRoot = targetRoot.worldToLocalMatrix * target.transform.localToWorldMatrix;

            Mesh s = source.sharedMesh, t = target.sharedMesh;
            int[] sGroup = Groups(s), tGroup = Groups(t);
            Vector2[] su = s.uv, tu = t.uv;
            var lookup = new Dictionary<long, int>();
            for (int i = 0; i < su.Length; i++) lookup.TryAdd(Key(sGroup[i], su[i]), i);
            map = new int[tu.Length];
            for (int i = 0; i < tu.Length; i++)
            {
                if (lookup.TryGetValue(Key(tGroup[i], tu[i]), out int j)) { map[i] = j; continue; }
                // A handful of verts differ by import (the teeth have one more); nearest UV in the group.
                float best = float.MaxValue;
                for (int k = 0; k < su.Length; k++)
                {
                    if (sGroup[k] != tGroup[i]) continue;
                    float d = (su[k] - tu[i]).sqrMagnitude;
                    if (d < best) { best = d; map[i] = k; }
                }
                Unmatched++;
            }
        }

        public Vector3[] TargetPositions => Transform(target.sharedMesh.vertices, targetToRoot);
        public Vector3[] SourcePositions => Transform(source.sharedMesh.vertices, sourceToRoot);

        private static long Key(int group, Vector2 uv) =>
            ((long)group << 50) | ((long)Mathf.RoundToInt(uv.x * 65536f) << 25) | (uint)Mathf.RoundToInt(uv.y * 65536f);

        private static int[] Groups(Mesh m)
        {
            var g = new int[m.vertexCount];
            for (int s = 0; s < m.subMeshCount; s++) foreach (int i in m.GetTriangles(s)) g[i] = s;
            return g;
        }
    }

    // ── Bones ───────────────────────────────────────────────

    /// <summary>Similarity (rotation + uniform scale) taking the Neutral_M vertices <paramref name="bone"/>
    /// drives onto their patient pairs, over all paired meshes.</summary>
    private static bool TryFit(List<MeshPair> pairs, string bone, out Matrix4x4 m)
    {
        var from = new List<Vector3>();
        var to = new List<Vector4>();
        foreach (MeshPair p in pairs)
        {
            int b = System.Array.FindIndex(p.source.bones, t => t != null && t.name == bone);
            if (b < 0) continue;
            BoneWeight[] w = p.source.sharedMesh.boneWeights;
            Vector3[] sp = p.SourcePositions, tp = p.TargetPositions;
            for (int i = 0; i < p.map.Length; i++)
            {
                if (WeightOf(w[p.map[i]], b) < FitMinWeight) continue;
                from.Add(sp[p.map[i]]);
                Vector3 t = tp[i];
                to.Add(new Vector4(t.x, t.y, t.z, 1f));
            }
        }
        bool enough = from.Count >= 4;
        m = enough ? KabschSolver.SolveKabsch(from.ToArray(), to.ToArray(), solveRotation: true, solveScale: true) : Matrix4x4.identity;
        return enough;
    }

    /// <summary>Patient bind relative to Neutral_M's for a bone both have.</summary>
    private static Matrix4x4 FitOfExisting(string name, Dictionary<string, Matrix4x4> src, Dictionary<string, Matrix4x4> tgt) =>
        src.TryGetValue(name, out Matrix4x4 s) && tgt.TryGetValue(name, out Matrix4x4 t) ? t * s.inverse : Matrix4x4.identity;

    /// <summary>Root-space bind matrix of every bone a renderer is skinned to.</summary>
    private static Dictionary<string, Matrix4x4> BindMatrices(SkinnedMeshRenderer r, Transform root)
    {
        var result = new Dictionary<string, Matrix4x4>();
        Matrix4x4 toRoot = root.worldToLocalMatrix * r.transform.localToWorldMatrix;
        Matrix4x4[] bindposes = r.sharedMesh.bindposes;
        for (int i = 0; i < r.bones.Length && i < bindposes.Length; i++)
            if (r.bones[i] != null) result[r.bones[i].name] = toRoot * bindposes[i].inverse;
        return result;
    }

    /// <summary>
    /// Copies Neutral_M's weights onto the patient where they involve an added bone (or, for the
    /// eyes, teeth and tongue, everywhere). Neutral_M bones the patient lacks and doesn't gain
    /// fold into their nearest patient ancestor. Extends the renderer's bones and bindposes.
    /// </summary>
    private static int Reweight(MeshPair p, Mesh mesh, Dictionary<string, Transform> srcBones,
        Dictionary<string, Transform> tgtBones, Dictionary<string, Matrix4x4> tgtBind, bool wholeMesh)
    {
        var bones = new List<Transform>(p.target.bones);
        var bindposes = new List<Matrix4x4>(mesh.bindposes);
        int IndexOf(string name)
        {
            int i = bones.FindIndex(b => b != null && b.name == name);
            if (i >= 0) return i;
            if (!tgtBones.TryGetValue(name, out Transform t) || !tgtBind.TryGetValue(name, out Matrix4x4 bind)) return -1;
            bones.Add(t);
            bindposes.Add((p.targetToRoot.inverse * bind).inverse);
            return bones.Count - 1;
        }
        // Neutral_M bone index → patient bone index (folding to ancestors).
        var remap = new int[p.source.bones.Length];
        var isAdded = new bool[p.source.bones.Length];
        for (int b = 0; b < remap.Length; b++)
        {
            remap[b] = -1;
            for (Transform t = p.source.bones[b]; t != null && remap[b] < 0; t = t.parent)
            {
                if (!AddedBone.IsMatch(t.name) && !tgtBind.ContainsKey(t.name)) continue;
                remap[b] = IndexOf(t.name);
                isAdded[b] = AddedBone.IsMatch(t.name);
            }
        }

        BoneWeight[] src = p.source.sharedMesh.boneWeights;
        BoneWeight[] dst = mesh.boneWeights;
        int changed = 0;
        for (int i = 0; i < dst.Length; i++)
        {
            BoneWeight w = src[p.map[i]];
            bool touchesAdded = (w.weight0 > 0f && isAdded[w.boneIndex0]) || (w.weight1 > 0f && isAdded[w.boneIndex1]) ||
                                (w.weight2 > 0f && isAdded[w.boneIndex2]) || (w.weight3 > 0f && isAdded[w.boneIndex3]);
            if (!wholeMesh && !touchesAdded) continue;
            var acc = new Dictionary<int, float>();
            void Add(int bone, float weight)
            {
                if (weight <= 0f || remap[bone] < 0) return;
                acc.TryGetValue(remap[bone], out float v);
                acc[remap[bone]] = v + weight;
            }
            Add(w.boneIndex0, w.weight0); Add(w.boneIndex1, w.weight1); Add(w.boneIndex2, w.weight2); Add(w.boneIndex3, w.weight3);
            if (acc.Count == 0) continue;
            dst[i] = ToBoneWeight(acc);
            changed++;
        }
        mesh.bindposes = bindposes.ToArray();
        mesh.boneWeights = dst;
        p.target.bones = bones.ToArray();
        return changed;
    }

    private static BoneWeight ToBoneWeight(Dictionary<int, float> acc)
    {
        var list = new List<KeyValuePair<int, float>>(acc);
        list.Sort((a, b) => b.Value.CompareTo(a.Value));
        float sum = 0f;
        for (int k = 0; k < list.Count && k < 4; k++) sum += list[k].Value;
        var w = new BoneWeight();
        float Get(int k) => k < list.Count ? list[k].Value / sum : 0f;
        int Idx(int k) => k < list.Count ? list[k].Key : 0;
        w.boneIndex0 = Idx(0); w.weight0 = Get(0);
        w.boneIndex1 = Idx(1); w.weight1 = Get(1);
        w.boneIndex2 = Idx(2); w.weight2 = Get(2);
        w.boneIndex3 = Idx(3); w.weight3 = Get(3);
        return w;
    }

    private static float WeightOf(BoneWeight w, int bone) =>
        (w.boneIndex0 == bone ? w.weight0 : 0f) + (w.boneIndex1 == bone ? w.weight1 : 0f) +
        (w.boneIndex2 == bone ? w.weight2 : 0f) + (w.boneIndex3 == bone ? w.weight3 : 0f);

    // ── Shapes ──────────────────────────────────────────────

    /// <summary>Neutral_M's shapes the patient doesn't have, copied per paired vertex.</summary>
    private static int CopyShapes(MeshPair p, Mesh mesh, HashSet<string> existing)
    {
        Mesh s = p.source.sharedMesh;
        Matrix4x4 toTarget = p.targetToRoot.inverse * p.sourceToRoot;
        var sv = new Vector3[s.vertexCount];
        var sn = new Vector3[s.vertexCount];
        int n = mesh.vertexCount, added = 0;
        var dv = new Vector3[n];
        var dn = new Vector3[n];
        for (int k = 0; k < s.blendShapeCount; k++)
        {
            string name = s.GetBlendShapeName(k);
            if (existing.Contains(name)) continue;
            s.GetBlendShapeFrameVertices(k, s.GetBlendShapeFrameCount(k) - 1, sv, sn, null);
            float max = 0f;
            for (int i = 0; i < n; i++)
            {
                dv[i] = toTarget.MultiplyVector(sv[p.map[i]]);
                // Neutral_M's normal deltas spread far past the vertices a shape moves (1.8 M of
                // 2.1 M entries), and the project serializes as text: the body asset was 337 MB.
                // Vertices that don't move keep their normals.
                bool moves = dv[i].sqrMagnitude > ShapeNoise * ShapeNoise;
                if (!moves) dv[i] = Vector3.zero;
                dn[i] = moves ? toTarget.MultiplyVector(sn[p.map[i]]) : Vector3.zero;
                max = Mathf.Max(max, dv[i].sqrMagnitude);
            }
            if (max < MinShapeDelta * MinShapeDelta) continue;
            mesh.AddBlendShapeFrame(name, 100f, dv, dn, null);
            added++;
        }
        return added;
    }

    /// <summary>Brow cards take the shapes of the closest patient skin, fading off with distance.</summary>
    private static Mesh CardShapes(SkinnedMeshRenderer card, Transform root, SkinnedMeshRenderer skinRenderer,
        Surface skin, HashSet<string> existing, out int added)
    {
        Mesh original = card.sharedMesh, skinMesh = skinRenderer.sharedMesh;
        Matrix4x4 cardToRoot = root.worldToLocalMatrix * card.transform.localToWorldMatrix;
        Matrix4x4 skinToRoot = root.worldToLocalMatrix * skinRenderer.transform.localToWorldMatrix;
        Matrix4x4 skinToCard = cardToRoot.inverse * skinToRoot;
        Vector3[] pos = Transform(original.vertices, cardToRoot);
        var hits = new Hit[pos.Length];
        var weight = new float[pos.Length];
        for (int i = 0; i < pos.Length; i++)
            if (skin.Closest(pos[i], out hits[i])) weight[i] = 1f - Mathf.InverseLerp(CardFull, CardZero, hits[i].distance);

        Mesh mesh = Object.Instantiate(original);
        mesh.name = original.name + "_Face";
        var sv = new Vector3[skinMesh.vertexCount];
        var dv = new Vector3[pos.Length];
        added = 0;
        for (int k = 0; k < skinMesh.blendShapeCount; k++)
        {
            string name = skinMesh.GetBlendShapeName(k);
            if (existing.Contains(name) || mesh.GetBlendShapeIndex(name) >= 0) continue;
            skinMesh.GetBlendShapeFrameVertices(k, skinMesh.GetBlendShapeFrameCount(k) - 1, sv, null, null);
            float max = 0f;
            for (int i = 0; i < pos.Length; i++)
            {
                dv[i] = weight[i] > 0f ? skinToCard.MultiplyVector(skin.Interpolate(hits[i], sv)) * weight[i] : Vector3.zero;
                if (dv[i].sqrMagnitude <= ShapeNoise * ShapeNoise) dv[i] = Vector3.zero;
                max = Mathf.Max(max, dv[i].sqrMagnitude);
            }
            if (max < MinShapeDelta * MinShapeDelta) continue;
            mesh.AddBlendShapeFrame(name, 100f, dv, null, null);
            added++;
        }
        return mesh;
    }

    private static int[] HeadTriangles(SkinnedMeshRenderer r)
    {
        int head = System.Array.FindIndex(r.bones, b => b != null && b.name == "CC_Base_Head");
        BoneWeight[] w = r.sharedMesh.boneWeights;
        int[] tris = r.sharedMesh.triangles;
        var result = new List<int>();
        for (int t = 0; t < tris.Length; t += 3)
            if (WeightOf(w[tris[t]], head) > 0.5f && WeightOf(w[tris[t + 1]], head) > 0.5f && WeightOf(w[tris[t + 2]], head) > 0.5f)
                result.AddRange(new[] { tris[t], tris[t + 1], tris[t + 2] });
        return result.ToArray();
    }

    // ── Closest point on a triangle soup, bucketed on a grid ──

    private struct Hit
    {
        public int tri;
        public Vector3 bary;
        public float distance;
    }

    private sealed class Surface
    {
        private const float Cell = 0.01f, SearchRadius = 0.02f;
        private readonly Vector3[] _p;
        private readonly int[] _tris;
        private readonly Dictionary<Vector3Int, List<int>> _grid = new Dictionary<Vector3Int, List<int>>();

        public Surface(Vector3[] positions, int[] tris)
        {
            _p = positions;
            _tris = tris;
            for (int t = 0; t < tris.Length; t += 3)
            {
                Vector3 a = _p[tris[t]], b = _p[tris[t + 1]], c = _p[tris[t + 2]];
                Vector3Int lo = CellOf(Vector3.Min(a, Vector3.Min(b, c)) - Vector3.one * SearchRadius);
                Vector3Int hi = CellOf(Vector3.Max(a, Vector3.Max(b, c)) + Vector3.one * SearchRadius);
                for (int x = lo.x; x <= hi.x; x++)
                for (int y = lo.y; y <= hi.y; y++)
                for (int z = lo.z; z <= hi.z; z++)
                {
                    var key = new Vector3Int(x, y, z);
                    if (!_grid.TryGetValue(key, out List<int> list)) _grid[key] = list = new List<int>();
                    list.Add(t);
                }
            }
        }

        public bool Closest(Vector3 point, out Hit hit)
        {
            hit = new Hit { tri = -1, distance = float.MaxValue };
            if (!_grid.TryGetValue(CellOf(point), out List<int> candidates)) return false;
            foreach (int t in candidates)
            {
                Vector3 q = ClosestOnTriangle(point, _p[_tris[t]], _p[_tris[t + 1]], _p[_tris[t + 2]], out Vector3 bary);
                float d = (q - point).magnitude;
                if (d < hit.distance) hit = new Hit { tri = t, bary = bary, distance = d };
            }
            return hit.tri >= 0 && hit.distance <= SearchRadius;
        }

        public Vector3 Interpolate(Hit hit, Vector3[] values) =>
            values[_tris[hit.tri]] * hit.bary.x + values[_tris[hit.tri + 1]] * hit.bary.y + values[_tris[hit.tri + 2]] * hit.bary.z;

        private static Vector3Int CellOf(Vector3 p) =>
            new Vector3Int(Mathf.FloorToInt(p.x / Cell), Mathf.FloorToInt(p.y / Cell), Mathf.FloorToInt(p.z / Cell));
    }

    /// <summary>Ericson, Real-Time Collision Detection §5.1.5, with barycentrics.</summary>
    private static Vector3 ClosestOnTriangle(Vector3 p, Vector3 a, Vector3 b, Vector3 c, out Vector3 bary)
    {
        Vector3 ab = b - a, ac = c - a, ap = p - a;
        float d1 = Vector3.Dot(ab, ap), d2 = Vector3.Dot(ac, ap);
        if (d1 <= 0f && d2 <= 0f) { bary = new Vector3(1, 0, 0); return a; }
        Vector3 bp = p - b;
        float d3 = Vector3.Dot(ab, bp), d4 = Vector3.Dot(ac, bp);
        if (d3 >= 0f && d4 <= d3) { bary = new Vector3(0, 1, 0); return b; }
        float vc = d1 * d4 - d3 * d2;
        if (vc <= 0f && d1 >= 0f && d3 <= 0f)
        {
            float v = d1 / (d1 - d3);
            bary = new Vector3(1 - v, v, 0);
            return a + v * ab;
        }
        Vector3 cp = p - c;
        float d5 = Vector3.Dot(ab, cp), d6 = Vector3.Dot(ac, cp);
        if (d6 >= 0f && d5 <= d6) { bary = new Vector3(0, 0, 1); return c; }
        float vb = d5 * d2 - d1 * d6;
        if (vb <= 0f && d2 >= 0f && d6 <= 0f)
        {
            float w = d2 / (d2 - d6);
            bary = new Vector3(1 - w, 0, w);
            return a + w * ac;
        }
        float va = d3 * d6 - d5 * d4;
        if (va <= 0f && d4 - d3 >= 0f && d5 - d6 >= 0f)
        {
            float w = (d4 - d3) / (d4 - d3 + (d5 - d6));
            bary = new Vector3(0, 1 - w, w);
            return b + w * (c - b);
        }
        float denom = 1f / (va + vb + vc);
        float vv = vb * denom, ww = vc * denom;
        bary = new Vector3(1 - vv - ww, vv, ww);
        return a + ab * vv + ac * ww;
    }

    // ── Helpers ─────────────────────────────────────────────

    private static Dictionary<string, Transform> Names(GameObject root)
    {
        var result = new Dictionary<string, Transform>();
        foreach (Transform t in root.GetComponentsInChildren<Transform>(true)) result.TryAdd(t.name, t);
        return result;
    }

    private static int Depth(Transform t)
    {
        int d = 0;
        for (; t != null; t = t.parent) d++;
        return d;
    }

    /// <summary>The patient mesh behind a previous run's <c>_Face</c> copy (FBX sub-asset or extracted
    /// hair mesh); any other mesh is returned as is.</summary>
    private static Mesh OriginalMesh(Mesh mesh)
    {
        if (mesh == null || !AssetDatabase.GetAssetPath(mesh).StartsWith(OutputFolder)) return mesh;
        string name = mesh.name.EndsWith("_Face") ? mesh.name.Substring(0, mesh.name.Length - "_Face".Length) : mesh.name;
        foreach (Object o in AssetDatabase.LoadAllAssetsAtPath(TargetModel))
            if (o is Mesh m && m.name == name) return m;
        var extracted = AssetDatabase.LoadAssetAtPath<Mesh>($"{TargetMeshFolder}/{name}.mesh");
        return extracted != null ? extracted : mesh;
    }

    private static SkinnedMeshRenderer FindRenderer(GameObject root, string name) =>
        System.Array.Find(root.GetComponentsInChildren<SkinnedMeshRenderer>(true), r => r.name == name);

    private static Vector3[] Transform(Vector3[] points, Matrix4x4 m)
    {
        var result = new Vector3[points.Length];
        for (int i = 0; i < points.Length; i++) result[i] = m.MultiplyPoint3x4(points[i]);
        return result;
    }

    private static readonly List<string> SavedPaths = new List<string>();

    /// <summary>
    /// Overwriting a mesh in place leaves the Editor's GPU blend shape buffers from its first load:
    /// renders kept showing the previous run's Jaw_Open while BakeMesh had the new one. Unloading
    /// and reimporting forces both to the data on disk.
    /// </summary>
    private static void ReloadSavedMeshes()
    {
        foreach (string path in SavedPaths)
        {
            var mesh = AssetDatabase.LoadAssetAtPath<Mesh>(path);
            if (mesh != null) Resources.UnloadAsset(mesh);
            AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceUpdate);
        }
        SavedPaths.Clear();
    }

    /// <summary>Overwrites an existing asset in place so references and GUIDs survive a re-run.</summary>
    private static Mesh Save(Mesh mesh, string assetName)
    {
        string path = $"{OutputFolder}/{assetName}.asset";
        SavedPaths.Add(path);
        var existing = AssetDatabase.LoadAssetAtPath<Mesh>(path);
        if (existing == null)
        {
            AssetDatabase.CreateAsset(mesh, path);
            return mesh;
        }
        EditorUtility.CopySerialized(mesh, existing);
        existing.name = assetName;
        Object.DestroyImmediate(mesh);
        return existing;
    }
}
