import copy
import time
from cProfile import label
from logging import critical
import torch
import torch.nn as nn
from torchvision.datasets import FashionMNIST
from torchvision import transforms
import torch.utils.data as Data
import numpy as np
import matplotlib.pyplot as plt
from model import LeNet
import pandas as pd
def train_val_data_process():
    train_data = FashionMNIST(root='./data',train=True,
                              transform=transforms.Compose([transforms.Resize(size=28),
                            transforms.ToTensor()]),download=True)

    train_data,val_data = Data.random_split(
                        train_data,
                [round(0.8*len(train_data)),round(0.2*len(train_data))])

    train_dataloader = Data.DataLoader(
                    dataset=train_data,
                    batch_size=32,shuffle=True,num_workers=8)

    val_dataloader = Data.DataLoader(
                    dataset=val_data,
                    batch_size=32, shuffle=True, num_workers=8)

    return  train_dataloader,val_dataloader

#train_dataloader,val_dataloader = train_val_data_process()

def train_model_process(model,train_dataloader,val_dataloader,num_epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
    criterion = nn.CrossEntropyLoss()
    model = model.to(device)
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0#最高精度值
    train_loss_all = []#训练集损失函数列表
    val_loss_all= []#验证集损失函数列表
    train_acc_all = []#训练集精度列表
    val_acc_all = []#验证集精度列表
    since = time.time()#当前时间

    for epoch in range(num_epochs):
        print("Epoch{}/{}".format(epoch+1,num_epochs))
        print("-"*10)

        train_loss = 0.0
        train_corrects = 0.0

        val_loss = 0.0
        val_corrects = 0.0

        train_num = 0
        val_num = 0

        for step,(b_x,b_y) in enumerate(train_dataloader):#训练集合
            b_x = b_x.to(device)
            b_y = b_y.to(device)

            model.train()

            output = model(b_x)

            pre_lab = torch.argmax(output,dim=1)#查找每一行中最大值对应的标行

            loss = criterion(output,b_y)#计算每一个batch的损失函数
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss+=loss.item()*b_x.size(0)#累加损失函数

            train_corrects += torch.sum(pre_lab==b_y.data)#如果预测正确就加1

            train_num+=b_x.size(0)#用于训练的样本数目
        for step,(b_x,b_y) in enumerate(val_dataloader):#测试集合
            b_x = b_x.to(device)
            b_y = b_y.to(device)

            model.eval()#设置模型为评估模式

            output = model(b_x)#前向传播过程，输入一个batch，输出为一个batch中对应的预测

            pre_lab = torch.argmax(output, dim=1)  # 查找每一行中最大值对应的标行
            loss = criterion(output, b_y)  # 计算每一个batch的损失函数
            val_loss += loss.item() * b_x.size(0)  # 累加损失函数

            val_corrects += torch.sum(pre_lab == b_y.data)  # 如果预测正确就加1

            val_num += b_x.size(0)  # 用于验证的样本数目

        #保存每次迭代的loss值与准确值

        train_loss_all.append(train_loss/train_num)
        train_acc_all.append(train_corrects.double().item()/train_num)
        val_loss_all.append(val_loss/val_num)
        val_acc_all.append(val_corrects.double().item()/val_num)

        print("第{}次 Train Loss:{:.4f} Train Acc: {:.4f}".format(epoch+1,train_loss_all[-1],train_acc_all[-1]))
        print("第{}次 Val Loss:{:.4f} Val Acc: {:.4f}".format(epoch + 1, val_loss_all[-1], val_acc_all[-1]))

        if val_acc_all[-1]>best_acc:
            best_acc = val_acc_all[-1]
            best_model_wts = copy.deepcopy(model.state_dict())
        time_use = time.time()-since#计算一轮训练的时间
        print("训练和验证耗费的时间{}".format(time_use))

        #以下代码有点疑惑确定要放在这个for循环里面吗
        #选择最优参数
        #加载最高准确率下的模型参数

    torch.save(best_model_wts,'./best_model.pth')

    train_process = pd.DataFrame(data={"epoch":range(num_epochs),
                                       "train_loss_all":train_loss_all,
                                       "val_loss_all":val_loss_all,
                                       "train_acc_all":train_acc_all,
                                       "val_acc_all":val_acc_all})

    return train_process

def matplot_acc_loss(train_process):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(train_process["epoch"],train_process.train_loss_all,'ro-',label="train loss")
    plt.plot(train_process["epoch"],train_process.val_loss_all,'bs-',label="val loss")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("loss")

    plt.subplot(1, 2, 2)
    plt.plot(train_process["epoch"], train_process.train_acc_all, 'ro-', label="train acc")
    plt.plot(train_process["epoch"], train_process.val_acc_all, 'bs-', label="val acc")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("acc")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    #将模型实例化
    LeNet = LeNet()
    train_dataloader,val_dataloader = train_val_data_process()
    train_process = train_model_process(LeNet, train_dataloader, val_dataloader, 20)
    matplot_acc_loss(train_process)
