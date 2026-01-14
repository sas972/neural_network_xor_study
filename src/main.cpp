#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

double sigmoidDerivative(double x) {
  double s = sigmoid(x);
  return s * (1.0 - s);
}

enum class ActivationType { SIGMOID, LEAKY_RELU };

static std::mt19937 &get_rng() {
  static std::random_device rd;
  static std::mt19937 gen(rd());
  return gen;
}

class Neuron {
  ActivationType activation;

public:
  std::vector<double> weights;
  std::vector<double> weight_velocities;
  double bias;
  double bias_velocity = 0.0;

  Neuron(int input_size, ActivationType act = ActivationType::LEAKY_RELU)
      : activation(act), weight_velocities(input_size, 0.0) {
    auto &gen = get_rng();
    std::uniform_real_distribution<double> dis(-1.0, 1.0);

    for (int i = 0; i < input_size; ++i) {
      weights.push_back(dis(gen));
    }

    bias = dis(gen);
  }

  double calculate(const std::vector<double> &inputs) {
    double ret = 0;
    for (int i = 0; i < weights.size(); ++i) {
      ret += weights[i] * inputs[i];
    }
    double z = ret + bias;
    if (activation == ActivationType::SIGMOID) {
      return sigmoid(z);
    } else {
      return std::max(0.01 * z, z); // leakyReLU
    }
  }

  double getDerivative(double output) {
    if (activation == ActivationType::SIGMOID) {
      return output * (1.0 - output);
    } else {
      return (output > 0) ? 1.0 : 0.01; // leakyReLU derivative
    }
  }

  void learn(const double delta, const std::vector<double> &inputs,
             double learning_rate, double alpha = 0.9) {
    assert(inputs.size() == weights.size());

    for (int i = 0; i < weights.size(); ++i) {
      // weight_velocities[i] = alpha * weight_velocities[i] + learning_rate *
      // delta * inputs[i];  // momentum weights[i] -= weight_velocities[i];
      weights[i] -= learning_rate * delta * inputs[i];
    }
    // bias_velocity = alpha * bias_velocity + learning_rate * delta; //
    // momentum bias -= bias_velocity;
    bias -= learning_rate * delta;
  }
};

struct Layer {
  std::vector<Neuron> neurons;
  Layer(int num_neurons, int input_size,
        ActivationType act = ActivationType::LEAKY_RELU) {
    for (int i = 0; i < num_neurons; ++i) {
      neurons.emplace_back(input_size, act);
    }
  }

  std::vector<double> calculate(const std::vector<double> &inputs) {
    std::vector<double> outputs;
    for (auto &n : neurons) {
      outputs.push_back(n.calculate(inputs));
    }
    return outputs;
  }

  void learn(const std::vector<double> &deltas,
             const std::vector<double> &inputs, double learning_rate) {
    assert(deltas.size() == neurons.size());

    for (int i = 0; i < neurons.size(); ++i) {
      neurons[i].learn(deltas[i], inputs, learning_rate);
    }
  }
};

struct Network {
  std::vector<Layer> layers;
  Network(const std::vector<int> &layer_sizes) {
    for (int i = 1; i < layer_sizes.size(); ++i) {
      ActivationType act = (i == layer_sizes.size() - 1)
                               ? ActivationType::SIGMOID
                               : ActivationType::LEAKY_RELU;
      layers.emplace_back(layer_sizes[i], layer_sizes[i - 1], act);
    }
  }

  std::vector<double> predict(const std::vector<double> &inputs) {
    std::vector<double> outputs = inputs;
    for (auto &l : layers) {
      outputs = l.calculate(outputs);
    }
    return outputs;
  }

  void train(const std::vector<double> &inputs,
             const std::vector<double> &targets, double learning_rate) {

    std::vector<std::vector<double>> layer_inputs;
    layer_inputs.push_back(inputs);

    std::vector<double> outputs = inputs;
    for (auto &l : layers) {
      outputs = l.calculate(outputs);
      layer_inputs.push_back(outputs);
    }

    std::vector<double> deltas;
    assert(outputs.size() == targets.size());
    for (int i = 0; i < outputs.size(); ++i) {
      double error = outputs[i] - targets[i];
      deltas.push_back(error *
                       layers.back().neurons[i].getDerivative(outputs[i]));
    }

    for (int i = layers.size() - 1; i >= 0; --i) {

      std::vector<double> prev_deltas;

      for (int j = 0; i > 0 && j < layers[i - 1].neurons.size(); ++j) {
        double sum_weight_delta = 0;
        for (int k = 0; k < layers[i].neurons.size(); ++k) {
          sum_weight_delta += layers[i].neurons[k].weights[j] * deltas[k];
        }
        auto prev_layer_output = layer_inputs[i][j];
        double delta =
            sum_weight_delta *
            layers[i - 1].neurons[j].getDerivative(prev_layer_output);
        prev_deltas.push_back(delta);
      }

      layers[i].learn(deltas, layer_inputs[i], learning_rate);
      deltas = prev_deltas;
    }
  }
};

struct XorInputsAndTargets {
  std::vector<std::vector<double>> inputs;
  std::vector<std::vector<double>> targets;
  XorInputsAndTargets() {
    inputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    targets = {{0}, {1}, {1}, {0}};
  }
};

int main() {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dis(0, 3);

  Network n({2, 3, 1});
  XorInputsAndTargets x;
  std::cout << "training starts\n";
  auto now = std::chrono::system_clock::now();
  for (int i = 0; i < 1000000; ++i) {
    int index = dis(gen);
    // std::cout << index << "\n";
    n.train(x.inputs[index], x.targets[index], 0.05);
  }
  auto end = std::chrono::system_clock::now();

  std::chrono::duration<double> elapsed_seconds = end - now;
  std::cout << "elapsed time: " << elapsed_seconds.count() << "s\n";
  std::cout << "training ends\n";
  std::cout << "#######################\n";
  for (int i = 0; i < 4; ++i) {
    std::cout << "#######################\n";
    std::cout << "Input: " << std::endl;
    std::cout << x.inputs[i][0] << " " << x.inputs[i][1] << std::endl;

    std::vector<double> outputs = n.predict(x.inputs[i]);
    std::cout << "Prediction: " << std::endl;
    for (auto &o : outputs) {
      std::cout << o << std::endl;
    }
  }
  return 0;
}