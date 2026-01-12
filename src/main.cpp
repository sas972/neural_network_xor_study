#include <random>
#include <iostream>

#include <cassert>

#include <chrono>

double sigmoid(double x)
{
    return 1.0 / (1.0 + std::exp(-x));
}

double ReLU(double x)
{
    return std::max(0.0, x);
}

double reluDerivative(double x)
{
    return x > 0 ? 1.0 : 0.0;
}

double tanh(double x)
{
    return std::tanh(x);
}

double leakyReLU(double x)
{
    return std::max(0.01 * x, x);
}

double leakyReLUDerivative(double x)
{
    return x > 0 ? 1.0 : 0.01;
}

class Neuron
{

public:
    std::vector<double> weights;
    std::vector<double> weight_velocities;
    double bias;
    double bias_velocity = 0.0;

    Neuron(int input_size) : weight_velocities(input_size, 0.0)
    {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<double> dis(-1.0, 1.0);

        for (int i = 0; i < input_size; ++i)
        {
            weights.push_back(dis(gen));
        }

        bias = dis(gen);
    }

    double calculate(const std::vector<double> &inputs)
    {
        int i = 0;
        double ret = 0;
        for (auto &w : weights)
        {
            ret += w * inputs[i++];
        }
        // return ret + bias;
        // return sigmoid(ret + bias);
        // return tanh(ret + bias);
        return ReLU(ret + bias);
        // return leakyReLU(ret + bias);
    }

    void learn(const double delta, const std::vector<double> &inputs, double learning_rate, double alpha = 0.9)
    {
        assert(inputs.size() == weights.size());

        for (int i = 0; i < weights.size(); ++i)
        {
            // weight_velocities[i] = alpha * weight_velocities[i] + learning_rate * delta * inputs[i];  // momentum
            // weights[i] -= weight_velocities[i];
            weights[i] -= learning_rate * delta * inputs[i];
        }
        // bias_velocity = alpha * bias_velocity + learning_rate * delta; // momentum
        // bias -= bias_velocity;
        bias -= learning_rate * delta;
    }
};

struct Layer
{
    std::vector<Neuron> neurons;
    Layer(int num_neurons, int input_size)
    {
        for (int i = 0; i < num_neurons; ++i)
        {
            neurons.emplace_back(input_size);
        }
    }

    std::vector<double> calculate(const std::vector<double> &inputs)
    {
        std::vector<double> outputs;
        for (auto &n : neurons)
        {
            outputs.push_back(n.calculate(inputs));
        }
        return outputs;
    }

    void learn(const std::vector<double> &deltas, const std::vector<double> &inputs, double learning_rate)
    {
        assert(deltas.size() == neurons.size());

        for (int i = 0; i < neurons.size(); ++i)
        {
            neurons[i].learn(deltas[i], inputs, learning_rate);
        }
    }
};

struct Network
{
    std::vector<Layer> layers;
    Network(const std::vector<int> &layer_sizes)
    {
        // layers.emplace_back(layer_sizes[0], 1);
        for (int i = 1; i < layer_sizes.size(); ++i)
        {
            layers.emplace_back(layer_sizes[i], layer_sizes[i - 1]);
        }
    }

    std::vector<double> predict(const std::vector<double> &inputs)
    {
        std::vector<double> outputs = inputs;
        for (auto &l : layers)
        {
            outputs = l.calculate(outputs);
        }
        return outputs;
    }

    void train(const std::vector<double> &inputs, const std::vector<double> &targets, double learning_rate)
    {
        // 1. lépés: ???
        std::vector<std::vector<double>> layer_inputs;
        layer_inputs.push_back(inputs);

        std::vector<double> outputs = inputs;
        for (auto &l : layers)
        {
            outputs = l.calculate(outputs);
            layer_inputs.push_back(outputs);
        }

        std::vector<double> deltas;
        assert(outputs.size() == targets.size());
        for (int i = 0; i < outputs.size(); ++i)
        {
            // deltas.push_back((outputs[i] - targets[i])); // linear
            // deltas.push_back((outputs[i] - targets[i]) * outputs[i] * (1 - outputs[i]));  // Sigmoid
            deltas.push_back((outputs[i] - targets[i]) * reluDerivative(outputs[i])); // ReLU
            // deltas.push_back((outputs[i] - targets[i]) * leakyReLUDerivative(outputs[i])); // leakyReLU
        }

        // 2. lépés: Hibák kiszámolása (visszafelé)

        for (int i = layers.size() - 1; i >= 0; --i)
        {

            std::vector<double> prev_deltas;

            for (int j = 0; i > 0 && j < layers[i - 1].neurons.size(); ++j)
            {
                double delta = 0;
                for (int k = 0; k < layers[i].neurons.size(); ++k)
                {
                    delta += layers[i].neurons[k].weights[j] * deltas[k];
                }
                auto act_inp = layer_inputs[i][j];
                // delta *= act_inp * (1 - act_inp); // Sigmoid
                delta *= reluDerivative(act_inp); // ReLU
                // delta *= leakyReLUDerivative(act_inp); // leakyReLU
                prev_deltas.push_back(delta);
            }

            // 3. lépés: Súlyok frissítése
            layers[i].learn(deltas, layer_inputs[i], learning_rate);
            deltas = prev_deltas;
        }
    }
};

struct XorInputsAndTargets
{
    std::vector<std::vector<double>> inputs;
    std::vector<std::vector<double>> targets;
    XorInputsAndTargets()
    {
        inputs = {
            {0, 0},
            {0, 1},
            {1, 0},
            {1, 1}};
        targets = {
            {0},
            {1},
            {1},
            {0}};
    }
};

int main()
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int> dis(0, 3);

    Network n({2, 3, 1});
    XorInputsAndTargets x;
    std::cout << "training starts\n";
    auto now = std::chrono::system_clock::now();
    for (int i = 0; i < 1000000; ++i)
    {
        int index = dis(gen);
        // std::cout << index << "\n";
        n.train(x.inputs[index], x.targets[index], 0.03);
    }
    auto end = std::chrono::system_clock::now();

    std::chrono::duration<double> elapsed_seconds = end - now;
    std::cout << "elapsed time: " << elapsed_seconds.count() << "s\n";
    std::cout << "training ends\n";
    std::cout << "#######################\n";
    for (int i = 0; i < 4; ++i)
    {
        std::cout << "#######################\n";
        std::cout << "Input: " << std::endl;
        std::cout << x.inputs[i][0] << " " << x.inputs[i][1] << std::endl;

        std::vector<double> outputs = n.predict(x.inputs[i]);
        std::cout << "Prediction: " << std::endl;
        for (auto &o : outputs)
        {
            std::cout << o << std::endl;
        }
    }
    return 0;
}