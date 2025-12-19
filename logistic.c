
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
float logistic_predict(float *features) {
    float linear_part = -0.14428210329671984;
    linear_part += features[0] * (-0.004935634443480828);
    linear_part += features[1] * (-0.23100718412644672);
    linear_part += features[2] * (-0.09702669773773549);
    linear_part += features[3] * (0.05620559386003759);
    linear_part += features[4] * (-0.4149113100016414);
    linear_part += features[5] * (0.05306422792975417);
    linear_part += features[6] * (-0.11349751239022375);
    linear_part += features[7] * (-0.06010050872383207);
    linear_part += features[8] * (0.10437143260074978);
    linear_part += features[9] * (0.016884365453442064);
    linear_part += features[10] * (-0.04852039725536293);
    linear_part += features[11] * (0.003131118290138944);
    linear_part += features[12] * (-0.2969079943992853);
    linear_part += features[13] * (0.25853567017863904);
    linear_part += features[14] * (-0.07307164724516904);
    linear_part += features[15] * (-0.05467978128616376);
    linear_part += features[16] * (0.08450216534011337);
    linear_part += features[17] * (0.047685011155776225);
    linear_part += features[18] * (-0.03385038488309463);
    linear_part += features[19] * (-0.02916689378359738);
    return sigmoid(linear_part);
}
