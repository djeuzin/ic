from torch import nn

def odin(data, model, loss_func=nn.CrossEntropyLoss(), temperature=1000, threshold=0.1, perturbation=1e-4, iterations=1):
    """
    Delineamento do algoritmo:
    - [x] Calcular softmax da entrada;
    - [x] Processar a entrada usando o log da softmax e perturbação;
    - [x] Calcular o softmax da entrada* processada e comparar com threshold.
    * Usando temperatura
    """
    counter = 0
    model.to(device)

    for xb, yb in data:
        xb = xb.to(device)
        yb = yb.to(device)

        xb.requires_grad = True

        pred = model(xb)

        # Temperature scaling
        pred = pred / temperature

        # Calculando o gradiente
        labels = torch.zeros(xb.shape[0]).to(device)

        for i in range(xb.shape[0]):
          labels[i] = pred[i].argmax()

        labels = labels.long()
        loss = loss_func(pred, labels)
        loss.backward()

        gradient = (torch.ge(xb.grad, 0))
        gradient = (gradient.float() - 0.5) * 2

        # Gerando novos inputs usando a fórmula:
        # x˜ = x - epsilon * sign(gradient_{wrt x}(log S(x, T)))
        new_input = torch.add(xb, -perturbation, gradient)
        new_output = model(new_input)
        new_output = F.softmax(new_output, dim=1)

        for i in range(new_output.shape[0]):
          if iterations < 2:
            print(f"Valor máximo do output {i}: {new_output[i].max()}")
          if new_output[i].max() <= threshold:
            counter += 1

        iterations += 1

    return counter