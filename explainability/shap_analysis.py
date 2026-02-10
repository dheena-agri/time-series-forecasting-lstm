import shap

def compute_shap(model, background, test_samples):
    explainer = shap.DeepExplainer(model, background)
    shap_values = explainer.shap_values(test_samples)
    return shap_values
