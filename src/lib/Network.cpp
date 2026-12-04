#include <Network.h>

#include <iostream>
#include <stdexcept>

namespace dnn {

Network::Network(
    std::vector<std::tuple<std::vector<std::vector<double>>,
    std::vector<double>, ActivationFunction*>> layerParameters,
    LossFunction* lossFunction) {

    ownedLossFunction = lossFunction;

    for (const auto& parameters : layerParameters) {
        const auto& weights = std::get<0>(parameters);
        const auto& bias = std::get<1>(parameters);
        ActivationFunction* activationFunction = std::get<2>(parameters);

        uint64_t inputDim = weights[0].size();
        uint64_t outputDim = weights.size();

        Layer* layer = new Layer(layers.size(), nextSeed,
                                 inputDim, outputDim,
                                 activationFunction);

        nextSeed++;

        layer->setParameters(weights, bias);
        layers.push_back(layer);
    }
}

Network::~Network() {
    for (Layer* layer : layers) {
        delete layer;
    }

    delete ownedLossFunction;
}


Network& Network::addLayer(uint64_t inputDim,
                           uint64_t outputDim,
                           ActivationFunction* activationFunction) {

    Layer* layer = new Layer(layers.size(), nextSeed,
                             inputDim, outputDim,
                             activationFunction);

    nextSeed++;

    layer->init();

    layers.push_back(layer);

    return *this;
}

const std::vector<double>& Network::getLayerInput(uint64_t layerId) const {
    if (layerId == 0) {
        return initialInput;
    }

    return layers[layerId - 1]->getActivationOutput();
}

void Network::fullForwardPropagation(const std::vector<double>& input) {
    initialInput = input;

    for (uint64_t i = 0; i < layers.size(); i++) {
        layers[i]->forwardPropagation(getLayerInput(i));
    }

    if (layers.empty()) {
        output = initialInput;
    } else {
        output = layers.back()->getActivationOutput();
    }
}

void Network::fullBackwardPropagation(
    const std::vector<double>& predictedOutput,
    const std::vector<double>& actualOutput) {

    if (ownedLossFunction == nullptr) {
        throw std::logic_error("No loss function set");
    }

    std::vector<double> dACurr =
        ownedLossFunction->getGradient(predictedOutput, actualOutput);

    for (std::size_t i = layers.size(); i > 0; i--) {
        layers[i - 1]->backwardPropagation(dACurr, getLayerInput(i - 1));

        dACurr = layers[i - 1]->getDPreviousLayerOutput();
    }
}

void Network::trainBatch(
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& actualOutputs,
    std::size_t batchSize, int epochs, double learningRate) {

    if (ownedLossFunction == nullptr) {
        throw std::logic_error("No loss function set");
    }

    if (inputs.empty() || actualOutputs.empty()) {
        throw std::invalid_argument("Inputs or actual outputs are empty");
    }

    if (inputs.size() != actualOutputs.size()) {
        throw std::invalid_argument("Inputs and actual outputs have different sizes");
    }

    if (batchSize == 0) {
        throw std::invalid_argument("Batch size must be greater than zero");
    }

    if (layers.empty() || layers.front()->getWeights().empty()) {
        throw std::invalid_argument("Network has no usable layers");
    }

    for (std::size_t i = 0; i < inputs.size(); i++) {
        if (inputs[i].size() != layers.front()->getWeights()[0].size()) {
            throw std::invalid_argument("Invalid input size");
        }

        if (actualOutputs[i].size() != layers.back()->getWeights().size()) {
            throw std::invalid_argument("Invalid output size");
        }
    }

    costHistory.clear();
    accuracyHistory.clear();

    for (int epoch = 0; epoch < epochs; epoch++) {
        double epochCost = 0.0;
        double epochAccuracy = 0.0;

        for (std::size_t i = 0; i < inputs.size(); i++) {
            fullForwardPropagation(inputs[i]);

            epochCost += ownedLossFunction->getCostValue(
                output, actualOutputs[i]);

            epochAccuracy += ownedLossFunction->getAccuracyValue(
                output, actualOutputs[i]);

            fullBackwardPropagation(output, actualOutputs[i]);

            if (i % batchSize == 0 || i == inputs.size() - 1) {
                for (Layer* layer : layers) {
                    layer->commitToWeights(learningRate);
                }
            }
        }

        costHistory.push_back(epochCost / inputs.size());
        accuracyHistory.push_back(epochAccuracy / inputs.size());
    }
}

double Network::computeAccuracy(
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& actualOutputs) {

    if (ownedLossFunction == nullptr) {
        throw std::logic_error("No loss function set");
    }

    if (inputs.empty() || actualOutputs.empty()) {
        throw std::invalid_argument("Inputs or actual outputs are empty");
    }

    if (inputs.size() != actualOutputs.size()) {
        throw std::invalid_argument("Inputs and actual outputs have different sizes");
    }

    if (layers.empty() || layers.front()->getWeights().empty()) {
        throw std::invalid_argument("Network has no usable layers");
    }

    for (std::size_t i = 0; i < inputs.size(); i++) {
        if (inputs[i].size() != layers.front()->getWeights()[0].size()) {
            throw std::invalid_argument("Invalid input size");
        }

        if (actualOutputs[i].size() != layers.back()->getWeights().size()) {
            throw std::invalid_argument("Invalid output size");
        }
    }

    double totalCorrect = 0.0;

    for (std::size_t i = 0; i < inputs.size(); i++) {
        fullForwardPropagation(inputs[i]);

        totalCorrect += ownedLossFunction->getAccuracyValue(
            output, actualOutputs[i]);
    }

    return totalCorrect / inputs.size();
}


void Network::setLossFunction(LossFunction* lossFunction) {
    delete this->ownedLossFunction;
    this->ownedLossFunction = lossFunction;
}

const LossFunction* Network::getLossFunction() const {
    return ownedLossFunction;
}

const std::vector<double>& Network::getOutput() const {
    return output;
}

const std::vector<double>& Network::getCostHistory() const {
    return costHistory;
}

const std::vector<double>& Network::getAccuracyHistory() const {
    return accuracyHistory;
}

const std::vector<Layer*>& Network::getLayers() const {
    return layers;
}

void Network::setLayers(std::vector<Layer*> newLayers) {
    for (Layer* layer : layers) {
        delete layer;
    }
    layers = std::move(newLayers);
    initialInput.clear();
    output.clear();
    costHistory.clear();
    accuracyHistory.clear();
}

}
