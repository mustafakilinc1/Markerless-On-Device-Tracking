using UnityEngine;


public class SentisTest : MonoBehaviour
{
    [SerializeField] private Unity.InferenceEngine.ModelAsset modelAsset;

    void Start()
    {
        if (modelAsset == null)
        {
            Debug.LogError("[SentisTest] No ModelAsset assigned.");
            return;
        }
        try
        {
            Unity.InferenceEngine.Model model = Unity.InferenceEngine.ModelLoader.Load(modelAsset);
            using var worker = new Unity.InferenceEngine.Worker(model, Unity.InferenceEngine.BackendType.GPUCompute);
            Debug.Log($"[SentisTest] Unity.Sentis 2.2.0 model loaded successfully (GPUCompute). Input: {model.inputs.Count} inputs, Output: {model.outputs.Count} outputs.");
        }
        catch (System.Exception ex)
        {
            Debug.LogError($"[SentisTest] Failed to load model: {ex.Message}");
        }
    }
}
