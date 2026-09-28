import torch
import torchvision
import sys

def setup_mobilenet(num_classes: int):
	param = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
	pre_trained_mobile_net_v2 = torchvision.models.mobilenet_v2(weights=param)

	in_features = pre_trained_mobile_net_v2.classifier[1].in_features
	pre_trained_mobile_net_v2.classifier = torch.nn.Sequential(
		torch.nn.Linear(in_features, num_classes),
	)

	mobile_net_v2 = torchvision.models.mobilenet_v2()

	mobile_net_v2.classifier = torch.nn.Sequential(
		torch.nn.Linear(in_features, num_classes),
	)

	return pre_trained_mobile_net_v2, mobile_net_v2