"""The whole idea of training, with a model that has only one weight."""
import torch

# Part 1: plain Python, six rounds of training
weight = 0.0               # the one number the model can change
input_value = 3.0          # the input given to the model
target_output = 12.0       # the output we want the model to produce
learning_rate = 0.04       # how big each adjustment is

for step in range(6):
    prediction = weight * input_value                           # 1. guess
    loss = (prediction - target_output) ** 2                    # 2. measure
    gradient = 2 * (prediction - target_output) * input_value   # 3. blame

    print(f"step {step}: weight {weight:.2f}  prediction {prediction:5.2f}  loss {loss:6.2f}  gradient {gradient:6.2f}")

    weight = weight - learning_rate * gradient                   # 4. nudge


# Part 2: the first round again, with PyTorch calculating the gradient
input_value = 3.0
target_output = 12.0
learning_rate = 0.04

weight = torch.tensor(0.0, requires_grad=True)

# 1. Forward pass: make a prediction
prediction = weight * input_value

# 2. Measure: calculate the loss
loss = (prediction - target_output) ** 2

# 3. Backward pass: calculate the gradient
loss.backward()

print("Gradient:", weight.grad)
# Gradient: tensor(-72.)

# 4. Nudge: update the weight
with torch.no_grad():
    weight -= learning_rate * weight.grad

print("Updated weight:", weight.item())
# Updated weight: 2.88
