using System;
using System.Reflection;
using System.Runtime.InteropServices;
using UnityEditor;
using UnityEngine;

namespace Experiment.EditorTools
{
    /// <summary>
    /// Borderless popup Game view covering the whole primary display (no tabs, no toolbar, above the taskbar),
    /// so the headset sees only the display content. Menus: Tools/Experiment/Display Fullscreen On|Off|Toggle.
    /// From the CLI:  unity command menu --path "Tools/Experiment/Display Fullscreen On"
    /// </summary>
    public static class ExperimentDisplayFullscreen
    {
        private static EditorWindow _popup;

        [DllImport("user32.dll")] private static extern int GetSystemMetrics(int n);
        [DllImport("user32.dll")] private static extern bool EnumThreadWindows(uint tid, EnumProc p, IntPtr l);
        [DllImport("user32.dll")] private static extern bool GetWindowRect(IntPtr h, out RECT r);
        [DllImport("user32.dll")] private static extern bool IsWindowVisible(IntPtr h);
        [DllImport("user32.dll")] private static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int cx, int cy, uint flags);
        [DllImport("kernel32.dll")] private static extern uint GetCurrentThreadId();
        private delegate bool EnumProc(IntPtr h, IntPtr l);
        [StructLayout(LayoutKind.Sequential)] private struct RECT { public int L, T, R, B; }

        [MenuItem("Tools/Experiment/Display Fullscreen On")]
        public static void Enter()
        {
            if (_popup != null) { Debug.Log("[ExperimentDisplay] fullscreen already on"); return; }
            int W = GetSystemMetrics(0), H = GetSystemMetrics(1);
            var gvType = typeof(Editor).Assembly.GetType("UnityEditor.GameView");
            _popup = (EditorWindow)ScriptableObject.CreateInstance(gvType);
            const BindingFlags F = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
            Set(gvType, _popup, "showToolbar", false);
            Set(gvType, _popup, "vSyncEnabled", true);
            Set(gvType, _popup, "selectedSizeIndex", 0);          // Free Aspect
            Set(gvType, _popup, "lowResolutionForAspectRatios", false);
            Set(gvType, _popup, "forceLowResolutionAspectRatio", false);
            _popup.ShowPopup();
            float ppp = Mathf.Max(1f, EditorGUIUtility.pixelsPerPoint);
            _popup.position = new Rect(0, 0, W / ppp, H / ppp);
            // Cover the taskbar and stay on top: pin the native window.
            uint tid = GetCurrentThreadId();
            EnumThreadWindows(tid, (h, l) =>
            {
                if (!IsWindowVisible(h)) return true;
                GetWindowRect(h, out RECT r);
                if (Math.Abs(r.R - r.L - W) <= 40 && Math.Abs(r.B - r.T - H) <= 80)
                    SetWindowPos(h, new IntPtr(-1), 0, 0, W, H, 0x0040 | 0x0010);   // HWND_TOPMOST, SHOWWINDOW|NOACTIVATE
                return true;
            }, IntPtr.Zero);
            Debug.Log($"[ExperimentDisplay] fullscreen popup {W}x{H} px (pixelsPerPoint {ppp})");
        }

        [MenuItem("Tools/Experiment/Display Fullscreen Off")]
        public static void Exit()
        {
            if (_popup != null) { _popup.Close(); _popup = null; }
        }

        [MenuItem("Tools/Experiment/Display Fullscreen Toggle")]
        public static void Toggle()
        {
            if (_popup != null) Exit(); else Enter();
        }

        private static void Set(Type t, object o, string name, object v)
        {
            const BindingFlags F = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
            var p = t.GetProperty(name, F);
            if (p != null && p.CanWrite) { try { p.SetValue(o, v); return; } catch (Exception e) { Debug.LogWarning("[ExperimentDisplay] " + name + ": " + e.Message); } }
            var f = t.GetField(name, F) ?? t.GetField("m_" + char.ToUpper(name[0]) + name.Substring(1), F);
            if (f != null) { try { f.SetValue(o, v); return; } catch { } }
            Debug.Log("[ExperimentDisplay] GameView has no '" + name + "' (ignored)");
        }
    }
}
