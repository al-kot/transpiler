float linear_predict(float *features) {
    float result = -0.0035171613825444314;
    result += features[0] * (80.00138482989723);
    result += features[1] * (98.57934009100016);
    result += features[2] * (5.567406509570761);
    result += features[3] * (0.002436626182073382);
    result += features[4] * (86.4661257773111);
    result += features[5] * (-0.0038856440661640995);
    result += features[6] * (69.43079863811224);
    result += features[7] * (-0.00032897671249368225);
    result += features[8] * (0.0025335548859184657);
    result += features[9] * (-0.003125816420368844);
    result += features[10] * (18.606711933561744);
    result += features[11] * (39.63536536196252);
    result += features[12] * (0.000343274740025406);
    result += features[13] * (3.103478338322512);
    result += features[14] * (-0.004409409675407076);
    result += features[15] * (26.386562953599775);
    result += features[16] * (-0.0022060393831837355);
    result += features[17] * (86.88265027614896);
    result += features[18] * (0.003546229425811953);
    result += features[19] * (0.0014051012296771859);
    return result;
}
