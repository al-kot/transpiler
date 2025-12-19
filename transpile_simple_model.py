import sys
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier

def generate_linear_regression_code(model):
    coefs = model.coef_
    intercept = model.intercept_

    code = "float linear_predict(float *features) {\n"
    code += f"    float result = {intercept};\n"
    for i, coef in enumerate(coefs):
        code += f"    result += features[{i}] * ({coef});\n"
    code += "    return result;\n"
    code += "}\n"
    return code

def generate_logistic_regression_code(model):
    coefs = model.coef_[0]
    intercept = model.intercept_[0]

    
    code = """
float exp_approx(float x, int n_term) {
    float sum = 1.0f;
    float term = 1.0f;
    for (int i = 1; i < n_term; i++) {
        term = term * x / i;
        sum += term;
    }
    return sum;
}

float sigmoid(float x) {
    float ex = exp_approx(-x, 10);
    return 1.0f / (1.0f + ex);
}
"""
    code += "float logistic_predict(float *features) {\n"
    code += f"    float linear_part = {intercept};\n"
    for i, coef in enumerate(coefs):
        code += f"    linear_part += features[{i}] * ({coef});\n"
    code += "    return sigmoid(linear_part);\n"
    code += "}\n"
    return code

def generate_tree_code(model):
    tree = model.tree_
    feature = tree.feature
    threshold = tree.threshold
    children_left = tree.children_left
    children_right = tree.children_right
    value = tree.value

    code = "int tree_predict(float *features) {\n"

    def aux(node, indent):
        indent_str = "    " * indent
        if children_left[node] == children_right[node]:
            class_idx = np.argmax(value[node][0])
            return f"{indent_str}return {class_idx};\n"
        else:
            c = f"{indent_str}if (features[{feature[node]}] <= {threshold[node]}) {{\n"
            c += aux(children_left[node], indent + 1)
            c += f"{indent_str}}} else {{\n"
            c += aux(children_right[node], indent + 1)
            c += f"{indent_str}}}\n"
            return c

    code += aux(0, 1)
    code += "}\n"
    return code

def transpile(model_path, output_c_path):
    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        print(f"Error: File {model_path} not found.")
        return

    c_code = ""

    if isinstance(model, LinearRegression):
        c_code = generate_linear_regression_code(model)
    elif isinstance(model, LogisticRegression):
        c_code = generate_logistic_regression_code(model)
    elif isinstance(model, DecisionTreeClassifier):
        c_code = generate_tree_code(model)
    else:
        print("Unknown model type.")
        return


    with open(output_c_path, 'w') as f:
        f.write(c_code)
    
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python transpile_simple_model.py <model.joblib> [output.c]")
        sys.exit(1)
    
    model_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "model_code.c"
    
    transpile(model_file, output_file)
