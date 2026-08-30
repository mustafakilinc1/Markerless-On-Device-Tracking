// Temporary diagnostic: logs the state of EVERY XRI interactor in the scene.
//
// Drop this on any always-active GameObject. It finds all interactors at Start,
// dumps their configuration once, then reports hover/select transitions and a
// periodic heartbeat showing whether each interactor's transform is actually
// moving.
//
// The question this exists to answer: when a grab "sticks", is it because the
// interactor is not tracking, not selecting, or selecting-but-not-driving the
// interactable. Remove once that is settled.

using System.Collections.Generic;
using System.Text;
using UnityEngine;
using UnityEngine.XR.Interaction.Toolkit;
using UnityEngine.XR.Interaction.Toolkit.Interactors;

public class InteractorDiagnostics : MonoBehaviour
{
    [Tooltip("Seconds between heartbeat lines. 0 disables the heartbeat (events still log).")]
    public float heartbeatInterval = 2f;

    [Tooltip("Only heartbeat for interactors that are currently hovering or selecting something.")]
    public bool heartbeatOnlyWhenActive = true;

    private readonly List<XRBaseInteractor> _interactors = new();
    private readonly Dictionary<XRBaseInteractor, Vector3> _lastPos = new();
    private float _nextHeartbeat;

    void Start()
    {
        _interactors.AddRange(FindObjectsByType<XRBaseInteractor>(
            FindObjectsInactive.Include, FindObjectsSortMode.None));

        var sb = new StringBuilder();
        sb.AppendLine($"[InteractorDiag] Found {_interactors.Count} interactor(s):");
        foreach (var i in _interactors)
        {
            if (i == null) continue;
            sb.AppendLine(
                $"  • {Path(i)} type={i.GetType().Name} " +
                $"enabled={i.enabled} activeInHierarchy={i.gameObject.activeInHierarchy} " +
                $"layers={i.interactionLayers.value} " +
                $"attach={(i.attachTransform != null ? i.attachTransform.name : "self")} " +
                $"mgr={(i.interactionManager != null ? i.interactionManager.name : "NULL")}");

            _lastPos[i] = i.transform.position;
            i.hoverEntered.AddListener(OnHoverEntered);
            i.hoverExited.AddListener(OnHoverExited);
            i.selectEntered.AddListener(OnSelectEntered);
            i.selectExited.AddListener(OnSelectExited);
        }
        Debug.Log(sb.ToString());
    }

    void OnDestroy()
    {
        foreach (var i in _interactors)
        {
            if (i == null) continue;
            i.hoverEntered.RemoveListener(OnHoverEntered);
            i.hoverExited.RemoveListener(OnHoverExited);
            i.selectEntered.RemoveListener(OnSelectEntered);
            i.selectExited.RemoveListener(OnSelectExited);
        }
    }

    private static string Path(Object o) => o == null ? "null" : o.name;

    private void OnHoverEntered(HoverEnterEventArgs a) =>
        Debug.Log($"[InteractorDiag] HOVER+ {Path(a.interactorObject as Object)} " +
                  $"-> {Path(a.interactableObject as Object)}");

    private void OnHoverExited(HoverExitEventArgs a) =>
        Debug.Log($"[InteractorDiag] HOVER- {Path(a.interactorObject as Object)} " +
                  $"-> {Path(a.interactableObject as Object)}");

    private void OnSelectEntered(SelectEnterEventArgs a) =>
        Debug.Log($"[InteractorDiag] SELECT+ {Path(a.interactorObject as Object)} " +
                  $"-> {Path(a.interactableObject as Object)} " +
                  $"ctrl={a.interactorObject.transform.position}");

    private void OnSelectExited(SelectExitEventArgs a) =>
        Debug.Log($"[InteractorDiag] SELECT- {Path(a.interactorObject as Object)} " +
                  $"-> {Path(a.interactableObject as Object)} " +
                  $"ctrl={a.interactorObject.transform.position}");

    void Update()
    {
        if (heartbeatInterval <= 0f || Time.unscaledTime < _nextHeartbeat) return;
        _nextHeartbeat = Time.unscaledTime + heartbeatInterval;

        foreach (var i in _interactors)
        {
            if (i == null) continue;

            int hovering = i.interactablesHovered.Count;
            int selecting = i.interactablesSelected.Count;
            if (heartbeatOnlyWhenActive && hovering == 0 && selecting == 0) continue;

            Vector3 pos = i.transform.position;
            _lastPos.TryGetValue(i, out var prev);
            _lastPos[i] = pos;

            // movedSinceLast is the key value: if it stays 0.000 while you are
            // physically moving the controller, the interactor is not tracked
            // and nothing downstream can work.
            Debug.Log($"[InteractorDiag] HB {Path(i)} " +
                      $"enabled={i.enabled} " +
                      $"hover={hovering} select={selecting} " +
                      $"movedSinceLast={Vector3.Distance(pos, prev):F3}m " +
                      $"pos={pos}");
        }
    }
}
