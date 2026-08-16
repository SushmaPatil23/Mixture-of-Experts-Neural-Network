import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# EXPERT NETWORK
class Expert(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        output_size
    ):
        super(Expert, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(
                input_size,
                hidden_size
            ),
            nn.ReLU(),
            nn.Linear(
                hidden_size,
                output_size
            )
        )

    def forward(self, x):
        return self.network(x)

# GATING NETWORK
class GatingNetwork(nn.Module):

    def __init__(
        self,
        input_size,
        num_experts
    ):

        super(
            GatingNetwork,
            self
        ).__init__()

        self.gate = nn.Linear(
            input_size,
            num_experts
        )


    def forward(self, x):
        gate_logits = self.gate(x)
        gate_probs = torch.softmax(
            gate_logits,
            dim=1
        )
        return gate_probs

# MIXTURE OF EXPERTS
class MoE(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        num_experts
    ):

        super(
            MoE,
            self
        ).__init__()

        self.num_experts = num_experts
        self.experts = nn.ModuleList([
            Expert(
                input_size,
                hidden_size,
                output_size
            )
            for _ in range(num_experts)
        ])

        self.gate = GatingNetwork(
            input_size,
            num_experts
        )

    def forward(self, x):
        gate_probs = self.gate(x)
        expert_outputs=[]
        for expert in self.experts:
            expert_outputs.append(
                expert(x)
            )

        expert_outputs=torch.stack(
            expert_outputs,
            dim=1
        )
        gate_probs=gate_probs.unsqueeze(2)
        output=torch.sum(
            gate_probs*
            expert_outputs,
            dim=1
        )
        return output

# MAIN LOOP
while True:

    print("\n====================")
    print("Select Dataset")
    print("1. MNIST")
    print("2. FashionMNIST")
    print("====================")

    choice=input(
        "Enter choice (1 or 2): "
    )
    transform=transforms.ToTensor()
    if choice=="1":
        dataset_name="MNIST"
        train_dataset=(
            torchvision.datasets.MNIST(
                root='./data',
                train=True,
                download=True,
                transform=transform
            )
        )

        test_dataset=(
            torchvision.datasets.MNIST(
                root='./data',
                train=False,
                download=True,
                transform=transform
            )
        )

    elif choice=="2":
        dataset_name="FashionMNIST"
        train_dataset=(
            torchvision.datasets.FashionMNIST(
                root='./data',
                train=True,
                download=True,
                transform=transform
            )
        )

        test_dataset=(
            torchvision.datasets.FashionMNIST(
                root='./data',
                train=False,
                download=True,
                transform=transform
            )
        )

    else:
        print("Invalid Choice")
        continue

    train_loader=DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True
    )

    test_loader=DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False
    )

    print(
        "Dataset:",
        dataset_name
    )
    print(
        "Training samples:",
        len(train_dataset)
    )
    print(
        "Testing samples:",
        len(test_dataset)
    )

    # RESULT FOLDER
    results_folder=(
        f"results/{dataset_name}"
    )
    os.makedirs(
        results_folder,
        exist_ok=True
    )
    existing_graphs=[

        file for file in
        os.listdir(
            results_folder
        )
        if file.startswith(
            "loss_graph_"
        )
    ]
    run_number=(
        len(
            existing_graphs
        )+1
    )
    print(
        f"Run:{run_number}"
    )

    # MODEL
    model=MoE(

        input_size=28*28,
        hidden_size=128,
        output_size=10,
        num_experts=3
    )

    criterion=(
        nn.CrossEntropyLoss()
    )

    optimizer=optim.Adam(
        model.parameters(),
        lr=0.001
    )

    # TRAINING
    num_epochs=5
    loss_history=[]
    
    for epoch in range(
        num_epochs
    ):
        model.train()
        total_loss=0
        for images,labels in train_loader:
            images=images.view(
                -1,
                28*28
            )
            outputs=model(
                images
            )
            loss=criterion(
                outputs,
                labels
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss+=(
                loss.item()
            )
            
        avg_loss=(
            total_loss/
            len(train_loader)
        )
        loss_history.append(
            avg_loss
        )
        print(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Loss:{avg_loss:.4f}"
        )

    # TESTING
    model.eval()
    correct=0
    total=0

    with torch.no_grad():
        for images,labels in test_loader:
            images=images.view(                -1,
                28*28
            )

            outputs=model(
                images
            )

            _,predicted=(
                torch.max(
                    outputs.data,
                    1
                )
            )

            total+=(
                labels.size(0)
            )

            correct+=(
                predicted==
                labels
            ).sum().item()

    accuracy=(
        100*
        correct/
        total
    )

    print(
        f"\nAccuracy:{accuracy:.2f}%"
    )

    # CSV SAVE
    csv_file=(
        f"{results_folder}/results.csv"
    )

    file_exists=(
        os.path.isfile(
            csv_file
        )
    )

    with open(
        csv_file,
        "a",
        newline=""
    ) as file:
        writer=csv.writer(
            file
        )
        if not file_exists:
            writer.writerow([
                "Run",
                "Dataset",
                "Experts",
                "Epochs",
                "LearningRate",
                "Accuracy"
            ])

        writer.writerow([
            run_number,
            dataset_name,
            3,
            num_epochs,
            0.001,
            f"{accuracy:.2f}"
        ])

    # GRAPH
    
    plt.figure(
        figsize=(8,5)
    )
    plt.plot(
        range(
            1,
            num_epochs+1
        ),
        loss_history,
        marker='o'
    )
    plt.xlabel(
        "Epoch"
    )
    plt.ylabel(
        "Loss"
    )
    plt.title(
        f"{dataset_name}\n"
        f"Accuracy:{accuracy:.2f}% | "
        f"Learning Rate:0.001"
    )
    plt.grid()
    plt.savefig(
        f"{results_folder}/loss_graph_{run_number}.png"
    )
    plt.show()

    # RUN AGAIN    
    print("\n====================")
    print("R = Run Again")
    print("E = Exit")
    print("====================")

    user_choice=input(
        "Enter choice: "
    ).upper()

    if user_choice=="E":
        print(
            "Program Closed"
        )
        break

    elif user_choice=="R":
        continue

    else:
        print(
            "Invalid choice. Exiting"
        )
        break