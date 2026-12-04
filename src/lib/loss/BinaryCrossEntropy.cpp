#include <loss/BinaryCrossEntropy.h>

#include <MathUtils.h>

#include <algorithm>
#include <cmath>

namespace dnn {
    double BinaryCrossEntropy::getCostValue(
    const std::vector<double>& predictedOutput,
    const std::vector<double>& actualOutput) const {

    std::size_t n = predictedOutput.size();

    std::vector<double> P(n);
    std::vector<double> Q(n);
    std::vector<double> R(n);

    for (std::size_t i = 0; i < n; i++) {
        P[i] = std::log(clampProbability(predictedOutput[i]));
        Q[i] = std::log(1.0 - clampProbability(predictedOutput[i]));
        R[i] = 1.0 - actualOutput[i];
    }

    return -(dotProduct(actualOutput, P) + dotProduct(R, Q)) / n;
}
double BinaryCrossEntropy::getAccuracyValue(
    const std::vector<double>& predictedOutput,
    const std::vector<double>& actualOutput) const {

    std::size_t n = predictedOutput.size();
    std::vector<double> V(n, 0.0);

    for (std::size_t i = 0; i < n; i++) {
        if (predictedOutput[i] > 0.5) {
            V[i] = 1.0;
        } else {
            V[i] = 0.0;
        }
    }

    double correct = 0.0;

    for (std::size_t i = 0; i < n; i++) {
        if (V[i] == actualOutput[i]) {
            correct++;
        }
    }

    return correct / n;
}
std::vector<double> BinaryCrossEntropy::getGradient(
    const std::vector<double>& predictedOutput,
    const std::vector<double>& actualOutput) const {

    std::size_t n = predictedOutput.size();
    std::vector<double> G(n, 0.0);

    for (std::size_t i = 0; i < n; i++) {
        double p = clampProbability(predictedOutput[i]);

        G[i] = -(actualOutput[i] / p -
                 (1.0 - actualOutput[i]) / (1.0 - p)) / n;
    }

    return G;
}

std::string BinaryCrossEntropy::getName() const {
    return "binary_cross_entropy";
}

}
