import torch
import torchvision
import sys

def setup_models(num_classes: int, folder: str) -> None:
	param = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
	pre_trained_mobile_net_v2 = torchvision.models.mobilenet_v2(weights=param)

	in_features = pre_trained_mobile_net_v2.classifier[1].in_features
	pre_trained_mobile_net_v2.classifier = torch.nn.Sequential(
		torch.nn.Linear(in_features, num_classes),
	)

	torch.save(pre_trained_mobile_net_v2.state_dict(), folder + "/pt_mobilenetv2.pt")
	print("Pre trained mobile net saved")

	mobile_net_v2 = torchvision.models.mobilenet_v2()

	mobile_net_v2.classifier = torch.nn.Sequential(
		torch.nn.Linear(in_features, num_classes),
	)

	torch.save(mobile_net_v2.state_dict(), folder + "/mobilenetv2.pt")

def main():
	args = sys.argv

	setup_models(int(args[1]), args[2])

if __name__ == "__main__":
	main()
