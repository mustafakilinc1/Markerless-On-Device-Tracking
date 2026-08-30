#if UNITY_EDITOR

using UnityEditor;
using UnityEngine;

[CustomEditor(typeof(TelemetrySplatAvatarController))]
public class TelemetrySplatAvatarControllerEditor : Editor
{
    private SerializedProperty _simulatedAngle;
    private SerializedProperty _minAngleLimit;
    private SerializedProperty _maxAngleLimit;

    private void OnEnable()
    {
        _simulatedAngle = serializedObject.FindProperty("simulatedAngle");
        _minAngleLimit = serializedObject.FindProperty("minAngleLimit");
        _maxAngleLimit = serializedObject.FindProperty("maxAngleLimit");
    }

    public override void OnInspectorGUI()
    {
        serializedObject.Update();

        float min = _minAngleLimit.floatValue;
        float max = _maxAngleLimit.floatValue;
        if (max < min) max = min;

        SerializedProperty prop = serializedObject.GetIterator();
        bool enterChildren = true;
        while (prop.NextVisible(enterChildren))
        {
            enterChildren = false;

            if (prop.name == "m_Script")
            {
                continue;
            }

            if (prop.name == "simulatedAngle")
            {
                EditorGUILayout.Slider(_simulatedAngle, min, max,
                    new GUIContent("Simulated Angle", "Simulated angle to test the joint articulation. Slider range follows Min/Max Angle Limit above."));
                continue;
            }

            EditorGUILayout.PropertyField(prop, true);
        }

        serializedObject.ApplyModifiedProperties();
    }
}

#endif
