import torch

def train(model, trainloader, optmizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0.0, 0.0

    for xb, yb in trainloader:
        xb, yb = xb.to(device), yb.to(device)

        optmizer.zero_grad()
        y_hat = model(xb)
        loss = criterion(y_hat, yb)
        loss.backward()
        optmizer.step()

        total_loss += loss.item() * xb.size(0)
        pred = y_hat.argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)

    return total_loss / total, correct / total

def validate(model, devloader, criterion, device):
    model.eval()

    total_loss, correct, total = 0.0, 0.0, 0.0

    with torch.no_grad():
        for xb, yb in devloader:
            xb, yb = xb.to(device), yb.to(device)

            y_hat = model(xb)
            loss = criterion(y_hat, yb)

            total_loss += loss.item() * xb.size(0)
            pred = y_hat.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)

    return total_loss / total, correct / total

def fit(model, epochs, trainloader, devloader, optimizer, criterion, device, patience=3):
    current_patience = 0
    best_val_acc = 0.0

    model.to(device)
    train_history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(epochs):
        train_loss, train_acc = train(model, trainloader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, devloader, criterion, device)

        train_history['train_loss'].append(train_loss)
        train_history['train_acc'].append(train_acc)
        train_history['val_loss'].append(val_loss)
        train_history['val_acc'].append(val_acc)

        print(f"Epoch {epoch+1}/{epochs} | "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            current_patience = 0
            torch.save(model.state_dict(), 'best_model.pt')
        else:
            current_patience += 1
            if current_patience >= patience:
                print("Early stop.")
                model.load_state_dict(torch.load('best_model.pt', weights_only=True))
                break

    return train_history