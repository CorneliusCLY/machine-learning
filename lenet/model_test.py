import torch
import torch.utils.data as Data
from scipy.ndimage import label
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from model import LeNet

def test_data_process():#下载测试数据
    test_data = FashionMNIST(root='./data',train=False,
                              transform=transforms.Compose([transforms.Resize(size=28),
                            transforms.ToTensor()]),download=True)



    test_dataloader = Data.DataLoader(
                    dataset=test_data,
                    batch_size=1,shuffle=True,num_workers=0)


    return  test_dataloader

def test_model_process(model,test_dataloader):
    device = "cuda" if torch.cuda.is_available() else "cpu"#可以去查一下这行代码和前面加torch.device有什么区别
    model = model.to(device)

    test_corrects = 0.0
    test_num = 0

    #只进行前向传播计算，不计算梯度，从而节约内存，加快运行速度
    with torch.no_grad():
        for test_data_x,test_data_y in test_dataloader:
            test_data_x = test_data_x.to(device)
            test_data_y = test_data_y.to(device)
            #设置模型为评估模式
            model.eval()
            output = model(test_data_x)

            pre_lab = torch.argmax(output,dim=1)

            test_corrects += torch.sum(pre_lab == test_data_y.data)
            test_num += test_data_x.size(0)

    test_acc = test_corrects.double().item() / test_num

    print("测试的准确率:{:.4f}".format(test_acc))

if __name__ == "__main__":
    #加载模型
    model = LeNet()
    model.load_state_dict(torch.load('best_model.pth', weights_only=True, map_location="cuda"))

    #加载测试数据
    test_dataloader = test_data_process()

    test_model_process(model,test_dataloader)

    #device = "cuda" if torch.cuda.is_available() else "cpu"

    #model = model.to(device)

    '''with torch.no_grad():
        for b_x,b_y in test_dataloader:
            b_x = b_x.to(device)
            b_y = b_y.to(device)

            #设置模型为验证模式
            model.eval()
            output =  model(b_x)
            pre_lab = torch.argmax(output,dim=1)
            result = pre_lab.item()
            label = b_y.item()
            print("预测值{0}-------------真实值{1}".format(result,label))'''