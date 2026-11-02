# Neural Network XOR Study

A lightweight, from-scratch C++20 implementation of a feedforward neural network (Multi-Layer Perceptron) designed to learn and solve the classic non-linear **XOR problem** using backpropagation.

## Overview

The XOR (exclusive OR) problem is a foundational benchmark in machine learning because it is not linearly separable—a single perceptron cannot solve it. This project implements a `2-3-1` neural network architecture (2 input neurons, 3 hidden neurons, 1 output neuron) in pure C++ using only the Standard Library, demonstrating forward propagation, activation functions, gradient descent, and backpropagation without external ML frameworks.

### Key Components (`src/main.cpp`)
- **`Neuron`**: Manages weights, bias, optional momentum velocities, forward activation (`SIGMOID` or `LEAKY_RELU`), and weight/bias updates.
- **`Layer`**: Groups neurons together and handles layer-wise forward calculation and parameter updates.
- **`Network`**: Orchestrates multiple layers, using **Leaky ReLU** for hidden layers and **Sigmoid** for the output layer, and implements full backpropagation in `Network::train()`.
- **`XorInputsAndTargets`**: Provides the truth table dataset for the XOR gate:
  - `(0, 0) -> 0`
  - `(0, 1) -> 1`
  - `(1, 0) -> 1`
  - `(1, 1) -> 0`

---

## Following the Neural Network's Evolution via Commit History

One of the main goals of this repository is educational: **you can follow the step-by-step construction and evolution of the neural network by walking through the Git commit history.** Each commit introduces a key concept in building and tuning a neural network:

1. **`c7cccd8` — `linear approx.`**
   - Initial structure of `Neuron`, `Layer`, and `Network` with purely linear activation ($f(z) = z$). Demonstrates why a linear network cannot solve non-linear problems like XOR even with multiple layers.
2. **`c7053d8` — `Sigmoid act. funct.`**
   - Introduces non-linearity using the **Sigmoid** activation function and its derivative $\sigma'(y) = y(1 - y)$ during backpropagation, enabling the network to learn XOR.
3. **`888f171` — `Leaky ReLU`**
   - Explores alternative activation functions (`ReLU`, `tanh`, and `Leaky ReLU`) to address vanishing gradients and improve hidden-layer learning dynamics.
4. **`48da39c` — `Momentum`**
   - Adds velocity tracking (`weight_velocities`, `bias_velocity`) and a momentum factor ($\alpha = 0.9$) to accelerate gradient descent and dampen oscillations.
5. **`7976b71` — `RELU without momentum`**
   - Experiments with standard ReLU activation without momentum and adjusts the learning rate.
6. **`cc6dce9` — `Refactor`**
   - Cleans up the architecture by introducing `ActivationType` (`SIGMOID` for the output layer, `LEAKY_RELU` for hidden layers), a shared static RNG (`get_rng()`), and encapsulated derivative calculations inside `Neuron::getDerivative()`.

> [!NOTE]
> **A quick heads-up on the final commit (`cc6dce9` - `Refactor`):**
> This commit also includes automatic code formatting (indentation and brace style changes) alongside the structural refactoring, which makes the raw diff harder to read—sorry about that!
>
> **Tip:** To inspect only the actual logic changes in the last commit while ignoring whitespace and formatting differences, run:
> ```bash
> git show -w cc6dce9
> ```

---

## Requirements & Building

### Prerequisites
- A C++20 compatible compiler (`clang++`, `g++`, or MSVC)
- [CMake](https://cmake.org/) (version 4.0 or compatible; adjust `cmake_minimum_required` in `CMakeLists.txt` if using an older CMake 3.x release)

### Build and Run

```bash
# Configure and generate build files
cmake -B build

# Compile the project
cmake --build build

# Run the executable
./build/neural_network
```

### Example Output

```text
training starts
elapsed time: 0.42s
training ends
#######################
#######################
Input: 
0 0
Prediction: 
0.0124
#######################
Input: 
0 1
Prediction: 
0.9891
#######################
Input: 
1 0
Prediction: 
0.9887
#######################
Input: 
1 1
Prediction: 
0.0108
```

