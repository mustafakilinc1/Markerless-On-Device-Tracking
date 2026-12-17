// Head scratch-region layout (floats). Must match qi::head in src/engine.h.
const int HM = 0, KPS = 6912, KP = 13824, PMEAN = 13832, PMAXB = 13960, PMAXL = 14088;
const int PLOGIT = 14092, PRES = 14096, ANGIN = 14100, H0 = 14120, H1 = 14184, AOUT = 14248, ANG = 14250, SIG = 14251;
float sigm(float v) { return 1.0 / (1.0 + exp(-v)); }
