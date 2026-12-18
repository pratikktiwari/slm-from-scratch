"""Step 0: the whole idea of training, with a model that has only one weight."""
import torch

weight = torch.tensor(0.0, requires_grad=True)                 # start with a bad guess
question, answer = 3.0, 12.0                                   # we want: weight * 3 = 12

for step in range(6):
    guess = weight * question                                  # forward pass
    loss = (guess - answer) ** 2                               # how wrong are we?
    loss.backward()                                            # which way should the weight move?
    print(f"step {step}: weight {weight.item():.2f}  guess {guess.item():5.2f}  "
          f"loss {loss.item():6.2f}  gradient {weight.grad.item():6.2f}")
    with torch.no_grad():
        weight -= 0.04 * weight.grad                           # take a small step downhill
        weight.grad = None
