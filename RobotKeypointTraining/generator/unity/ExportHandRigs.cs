// Run in the open Unity Editor of the MR Trainer project (read-only; touches no scene):
//   unity command --project-path "<project>" eval_file --file generator/unity/ExportHandRigs.cs
// then: python -m generator.hands --convert "%TEMP%/rkt_hand_export"
// Read-only: exports the XR Hands sample rigs exactly as Unity imported them.
var outDir = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "rkt_hand_export");
System.IO.Directory.CreateDirectory(outDir);
var inv = System.Globalization.CultureInfo.InvariantCulture;
string F(float v) => v.ToString("R", inv);
string V3(UnityEngine.Vector3 v) => "[" + F(v.x) + "," + F(v.y) + "," + F(v.z) + "]";
string Q(UnityEngine.Quaternion q) => "[" + F(q.x) + "," + F(q.y) + "," + F(q.z) + "," + F(q.w) + "]";
var report = new System.Text.StringBuilder();
foreach (var name in new[] { "RightHand", "LeftHand" })
{
    var path = "Assets/Samples/XR Hands/1.7.3/HandVisualizer/Models/" + name + ".fbx";
    var root = UnityEditor.AssetDatabase.LoadAssetAtPath<UnityEngine.GameObject>(path);
    var smr = root.GetComponentInChildren<UnityEngine.SkinnedMeshRenderer>(true);
    var mesh = smr.sharedMesh;
    var sb = new System.Text.StringBuilder();
    sb.Append("{\"name\":\"" + name + "\",");
    // full transform hierarchy (asset), relative to the model root
    var all = root.GetComponentsInChildren<UnityEngine.Transform>(true);
    var idx = new System.Collections.Generic.Dictionary<UnityEngine.Transform, int>();
    for (int i = 0; i < all.Length; i++) idx[all[i]] = i;
    sb.Append("\"nodes\":[");
    for (int i = 0; i < all.Length; i++)
    {
        var t = all[i];
        int parent = (t == root.transform || t.parent == null || !idx.ContainsKey(t.parent)) ? -1 : idx[t.parent];
        sb.Append(i > 0 ? "," : "").Append("{\"name\":\"" + t.name + "\",\"parent\":" + parent +
            ",\"lp\":" + V3(t.localPosition) + ",\"lr\":" + Q(t.localRotation) + ",\"ls\":" + V3(t.localScale) + "}");
    }
    sb.Append("],");
    sb.Append("\"smr_node\":" + idx[smr.transform] + ",");
    sb.Append("\"root_bone\":" + (smr.rootBone != null ? idx[smr.rootBone] : -1) + ",");
    sb.Append("\"bones\":[");
    for (int i = 0; i < smr.bones.Length; i++) sb.Append(i > 0 ? "," : "").Append(idx[smr.bones[i]]);
    sb.Append("],\"bindposes\":[");
    var bp = mesh.bindposes;
    for (int i = 0; i < bp.Length; i++)
    {
        sb.Append(i > 0 ? "," : "").Append("[");
        for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) sb.Append((r + c > 0 ? "," : "") + F(bp[i][r, c]));
        sb.Append("]");
    }
    sb.Append("],\"vertices\":[");
    var vs = mesh.vertices; for (int i = 0; i < vs.Length; i++) sb.Append(i > 0 ? "," : "").Append(V3(vs[i]));
    sb.Append("],\"normals\":[");
    var ns = mesh.normals; for (int i = 0; i < ns.Length; i++) sb.Append(i > 0 ? "," : "").Append(V3(ns[i]));
    sb.Append("],\"triangles\":[");
    var tr = mesh.triangles; for (int i = 0; i < tr.Length; i++) sb.Append(i > 0 ? "," : "").Append(tr[i]);
    sb.Append("],\"weights\":[");
    var bw = mesh.boneWeights;
    for (int i = 0; i < bw.Length; i++)
    {
        var w = bw[i];
        sb.Append(i > 0 ? "," : "").Append("[" + w.boneIndex0 + "," + w.boneIndex1 + "," + w.boneIndex2 + "," + w.boneIndex3 + "," +
            F(w.weight0) + "," + F(w.weight1) + "," + F(w.weight2) + "," + F(w.weight3) + "]");
    }
    var mat = smr.sharedMaterial;
    sb.Append("],\"material\":{\"name\":\"" + mat.name + "\",\"shader\":\"" + mat.shader.name + "\"");
    foreach (var p in new[] { "_Smoothness", "_Metallic", "_SpecularHighlights", "_EnvironmentReflections", "_Surface", "_WorkflowMode", "_Glossiness", "_SmoothnessTextureChannel" })
        if (mat.HasProperty(p)) sb.Append(",\"" + p + "\":" + F(mat.GetFloat(p)));
    foreach (var p in new[] { "_BaseColor", "_SpecColor", "_EmissionColor" })
        if (mat.HasProperty(p)) { var c = mat.GetColor(p); sb.Append(",\"" + p + "\":[" + F(c.r) + "," + F(c.g) + "," + F(c.b) + "," + F(c.a) + "]"); }
    sb.Append(",\"keywords\":\"" + string.Join(" ", mat.shaderKeywords) + "\"");
    sb.Append("}}");
    System.IO.File.WriteAllText(System.IO.Path.Combine(outDir, name + ".json"), sb.ToString());
    report.AppendLine(name + ": verts=" + vs.Length + " tris=" + tr.Length / 3 + " bones=" + smr.bones.Length + " nodes=" + all.Length + " smr=" + smr.name + " mat=" + mat.name + "/" + mat.shader.name + " rootRot=" + Q(root.transform.localRotation) + " rootScale=" + V3(root.transform.localScale));
}
// URP environment/ambient that a Lit hand would see in the generation scene (scene file values are read separately)
report.AppendLine("ambientMode=" + UnityEngine.RenderSettings.ambientMode + " ambientLight=" + UnityEngine.RenderSettings.ambientLight + " ambientIntensity=" + UnityEngine.RenderSettings.ambientIntensity + " reflIntensity=" + UnityEngine.RenderSettings.reflectionIntensity + " activeScene=" + UnityEngine.SceneManagement.SceneManager.GetActiveScene().path);
return report.ToString();
