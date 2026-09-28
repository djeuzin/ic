import torch
import torchvision
import sys
import yaml

from dataset import get_dataloader
from ood_algorithms import odin
from train import fit, validate
from load_models import setup_mobilenet

def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load configs
    with open("configs/setup.yaml") as f:
        config = yaml.safe_load(f)

    # Load models
    with open("configs/models.yaml") as f:
        models = yaml.safe_load(f)

    # Load experiment configurations
    with open("configs/experiment.yaml") as f:
        exp_config = yaml.safe_load(f)

    # Load models
    pt_mobilenet, mobilenet = setup_mobilenet(60)

    # Load data
    trainloader, trainset = get_dataloader(config['exp_train_csv'], config['main_dir'], exp_config['batch_size'])
    testloader, testset = get_dataloader(config['exp_test_csv'], config['main_dir'], exp_config['batch_size'])
    valloader, valset = get_dataloader(config['exp_val_csv'], config['main_dir'], exp_config['batch_size'])
    oodloader, oodset = get_dataloader(config['mixed_breed_csv'], config['main_dir'], exp_config['batch_size'])

    lr = exp_config["pt_mobilenet"]["learning_rate"]
    wd = exp_config["pt_mobilenet"]["weight_decay"]
    epochs = exp_config["pt_mobilenet"]["epochs"]
    
    if "CrossEntropy" in exp_config["pt_mobilenet"]["criterion"]:
        criterion = torch.nn.CrossEntropyLoss()
    else:
        print("Invalid criterion selected")
        return

    if "AdamW" in exp_config["pt_mobilenet"]["optimizer"]:
        optimizer = torch.optim.AdamW(pt_mobilenet.parameters(), lr=lr, weight_decay=wd)
    else:
        print("Invalid optimizer selected")
        return

    # Run experiment
    print("Experiment start")
    # Train model
    fit(pt_mobilenet, epochs, trainloader, valloader, optimizer, criterion, device)

    # Test model
    validate(pt_mobilenet, testloader, criterion, device)

    # Test OOD
    false_positives = odin(testloader, pt_mobilenet)

    true_positives = odin(oodloader, pt_mobilenet)

    print(false_positives, true_positives)

if __name__ == "__main__":
    main()