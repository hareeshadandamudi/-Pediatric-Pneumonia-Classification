import os
import cv2 as cv
from numpy import matlib
from AOA import AOA
from FSA import FSA
from GEO import GEO
from Global_Vars import Global_Vars
from Image_Results import Sample_Images
from Model_DCNN import Model_DCNN
from Model_DenseNet121 import Model_DenseNet121
from Model_ResNet import Model_ResNet50
from Model_shuffleNet import Model_shuffleNet
from Objfun import objfun
from Plot_Results import *
from Proposed import Proposed
from RTHA import RTHA

# Read Dataset
an = 0
if an == 1:
    Image = []
    Target = []
    path = './Dataset/Pediatric Chest X-ray Pneumonia/train'
    out_dir = os.listdir(path)
    for i in range(len(out_dir)):
        folder = path + '/' + out_dir[i]
        in_dir = os.listdir(folder)
        for j in range(len(in_dir)):
            FileName = folder + '/' + in_dir[j]
            Img = cv.imread(FileName)
            Resize_Img = cv.resize(Img, (256, 256))
            Image.append(Resize_Img)
            Target.append(i)

    Target = np.reshape(Target, (-1, 1))
    index = np.arange(len(Image))
    np.random.shuffle(index)
    Org_Img = np.asarray(Image)
    Shuffled_Datas = Org_Img[index]
    Shuffled_Target = Target[index]
    np.save('Index.npy', index)
    np.save('Image.npy', Shuffled_Datas)
    np.save('Target.npy', Shuffled_Target)

# Optimization for Classification
an = 0
if an == 1:
    Data = np.load('Image.npy', allow_pickle=True)
    Target = np.load('Target.npy', allow_pickle=True)
    Global_Vars.Data = Data
    Global_Vars.Target = Target
    Npop = 10
    Chlen = 3  # Hidden Neuron count, No. of Epochs, Activation Function
    xmin = matlib.repmat([5, 5, 1], Npop, 1)
    xmax = matlib.repmat([255, 50, 5], Npop, 1)
    fname = objfun
    initsol = np.zeros((Npop, Chlen))
    for p1 in range(initsol.shape[0]):
        for p2 in range(initsol.shape[1]):
            initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
    Max_iter = 50

    print("GEO...")
    [bestfit1, fitness1, bestsol1, time] = GEO(initsol, fname, xmin, xmax, Max_iter)  # GEO

    print("FSA...")
    [bestfit2, fitness2, bestsol2, time1] = FSA(initsol, fname, xmin, xmax, Max_iter)  # FSA

    print("RTHA...")
    [bestfit3, fitness3, bestsol3, time2] = RTHA(initsol, fname, xmin, xmax, Max_iter)  # RTHA

    print("AOA...")
    [bestfit4, fitness4, bestsol4, time3] = AOA(initsol, fname, xmin, xmax, Max_iter)  # AOA

    print("Proposed...")
    [bestfit5, fitness5, bestsol5, time4] = Proposed(initsol, fname, xmin, xmax, Max_iter)  # Proposed

    BestSol = [bestsol1, bestsol2, bestsol3, bestsol4, bestsol5]
    np.save('BestSol.npy', BestSol)

# Classification
an = 0
if an == 1:
    Image = np.load('Image.npy', allow_pickle=True)
    Target = np.load('Target.npy', allow_pickle=True)
    BestSol = np.load('BestSol.npy', allow_pickle=True)
    LearningPer = [35, 45, 55, 65]
    EVAL = []
    for act in range(len(LearningPer)):
        learnperc = round(Image.shape[0] * LearningPer[act])  # Split Training and Testing Datas
        Train_Data = Image[:learnperc, :]
        Train_Target = Target[:learnperc, :]
        Test_Data = Image[learnperc:, :]
        Test_Target = Target[learnperc:, :]
        Eval = np.zeros((10, 25))
        for j in range(BestSol.shape[0]):
            print(act, j)
            sol = np.round(BestSol[j, :]).astype(np.int16)
            Eval[j, :], pred = Model_shuffleNet(Train_Data, Train_Target, Test_Data, Test_Target,
                                            sol)  # Model CASNet  With Optimization
        Eval[5, :], pred1 = Model_DenseNet121(Train_Data, Train_Target, Test_Data, Test_Target)  # Model DenseNet
        Eval[6, :], pred2 = Model_ResNet50(Train_Data, Train_Target, Test_Data,
                                           Test_Target)  # Model ResNet50
        Eval[7, :], pred3 = Model_DCNN(Train_Data, Train_Target, Test_Data, Test_Target)  # Model DCNN
        Eval[8, :], pred4 = Model_shuffleNet(Train_Data, Train_Target, Test_Data,
                                         Test_Target)  # Model CASNet  Without optimization
        Eval[9, :] = Eval[4, :]
        EVAL.append(Eval)
    np.save('Evaluate_all.npy', EVAL)  # Save Eval all

plotConvResults()
Plot_ROC_Curve()
plot_results()
Table()
Sample_Images()
