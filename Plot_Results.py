import numpy as np
from matplotlib import pyplot as plt, patheffects
from prettytable import PrettyTable
from itertools import cycle
from sklearn import metrics
from sklearn.metrics import roc_curve, roc_auc_score
import warnings

warnings.filterwarnings('ignore')


def Statistical(data):
    Min = np.min(data)
    Max = np.max(data)
    Mean = np.mean(data)
    Median = np.median(data)
    Std = np.std(data)
    return np.asarray([Min, Max, Mean, Median, Std])


def plotConvResults():
    # matplotlib.use('TkAgg')
    Fitness = np.load('Fitness.npy', allow_pickle=True)
    Algorithm = ['TERMS', 'GEO-AMC-CASNet', 'FSA-AMC-CASNet', 'RTHA-AMC-CASNet', 'AOA-AMC-CASNet', 'RAPAO-AMC-CASNet']
    Terms = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
    Conv_Graph = np.zeros((len(Algorithm) - 1, len(Terms)))
    for j in range(len(Algorithm) - 1):  # for 5 algms
        Conv_Graph[j, :] = Statistical(Fitness[j, :])

    Table = PrettyTable()
    Table.add_column(Algorithm[0], Terms)
    for j in range(len(Algorithm) - 1):
        Table.add_column(Algorithm[j + 1], Conv_Graph[j, :])
    print('-------------------------------------------------- Statistical Analysis  ',
          '--------------------------------------------------')
    print(Table)

    fig = plt.figure()
    fig.canvas.manager.set_window_title('Convergence Curve')
    length = np.arange(Fitness.shape[1])
    plt.plot(length, Fitness[0, :], color='#FF69B4', linewidth=3, marker='*', markerfacecolor='red',
             markersize=12, label=Algorithm[1])
    plt.plot(length, Fitness[1, :], color='#7D26CD', linewidth=3, marker='*', markerfacecolor='#00FFFF',
             markersize=12, label=Algorithm[2])
    plt.plot(length, Fitness[2, :], color='#FF00FF', linewidth=3, marker='*', markerfacecolor='blue',
             markersize=12, label=Algorithm[3])
    plt.plot(length, Fitness[3, :], color='#43CD80', linewidth=3, marker='*', markerfacecolor='magenta',
             markersize=12, label=Algorithm[4])
    plt.plot(length, Fitness[4, :], color='k', linewidth=3, marker='*', markerfacecolor='black',
             markersize=12, label=Algorithm[5])
    plt.xlabel('No. of Iteration')
    plt.ylabel('Cost Function')
    plt.legend(loc=1)
    plt.savefig("./Results/Conv.png")
    plt.show()


def Plot_ROC_Curve():
    cls = ['DenseNet121', 'ResNet50', 'DCNN', 'MC-CASNet', 'RAPAO-AMC-CASNet']
    Actual = np.load('Target.npy', allow_pickle=True)
    lenper = round(Actual.shape[0] * 0.75)
    Actual = Actual[lenper:, :]
    fig = plt.figure()
    fig.canvas.manager.set_window_title('ROC Curve')
    colors = cycle(["blue", "darkorange", "limegreen", "deeppink", "black"])
    for i, color in zip(range(len(cls)), colors):  # For all classifiers
        Predicted = np.load('Y_Score.npy', allow_pickle=True)[i]
        false_positive_rate, true_positive_rate, _ = roc_curve(Actual.ravel(), Predicted.ravel())
        roc_auc = roc_auc_score(Actual.ravel(), Predicted.ravel())
        roc_auc = roc_auc * 100

        plt.plot(
            false_positive_rate,
            true_positive_rate,
            color=color,
            lw=2,
            label=f'{cls[i]} (AUC = {roc_auc:.2f} %)',
        )

    plt.plot([0, 1], [0, 1], "k--", lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.title('Accuracy')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    path = "./Results/ROC.png"
    plt.savefig(path)
    plt.show()


def Table():
    eval = np.load('Evaluates.npy', allow_pickle=True)
    Algorithm = ['Activation_Function', 'GEO-AMC-CASNet', 'FSA-AMC-CASNet', 'RTHA-AMC-CASNet', 'AOA-AMC-CASNet', 'RAPAO-AMC-CASNet']
    Classifier = ['Activation_Function', 'DenseNet121', 'ResNet50', 'DCNN', 'MC-CASNet', 'RAPAO-AMC-CASNet']
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR', 'F1 Score',
             'MCC', 'FOR', 'PT', 'CSI', 'BA', 'FM', 'BM', 'MK', 'LR+', 'LR-', 'DOR', 'Prevalence']
    Graph_Terms = np.array([0, 2, 4, 6, 9, 15]).astype(int)
    Table_Terms = [0, 2, 4, 6, 9, 15]
    table_terms = [Terms[i] for i in Table_Terms]
    Act = ['Linear', 'Tanh', 'Relu', 'Softmax', 'Sigmoid']
    for k in range(len(Table_Terms)):
        value = eval[:, :, 4:]

        Table = PrettyTable()
        Table.add_column(Algorithm[0], Act)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], value[:, j, Graph_Terms[k]])
        print('-----------------------------------------', table_terms[k], '  Algorithm Comparison',
              '-----------------------------------------')
        print(Table)

        Table = PrettyTable()
        Table.add_column(Classifier[0], Act)
        for j in range(len(Classifier) - 1):
            Table.add_column(Classifier[j + 1], value[:, len(Algorithm) + j - 1, Graph_Terms[k]])
        print('-------------------------------------------', table_terms[k], '  Classifier Comparison',
              '-------------------------------------------')
        print(Table)


def plot_results():
    eval = np.load('Evaluate_all.npy', allow_pickle=True)
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR', 'F1 Score', 'MCC',
             'FOR', 'PT', 'CSI', 'BA', 'FM', 'BM', 'MK', 'Lrplus', 'Lrminus', 'DOR', 'Prevalence']
    Graph_Terms = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 13, 14, 15, 16]

    Learn_Per = [35, 45, 55, 65]
    Algorithm = ['GEO-AMC-CASNet', 'FSA-AMC-CASNet', 'RTHA-AMC-CASNet', 'AOA-AMC-CASNet', 'RAPAO-AMC-CASNet']
    Classifier = ['DenseNet121', 'ResNet50', 'DCNN', 'MC-CASNet', 'RAPAO-AMC-CASNet']

    # Iterate through the evaluation data and plot for each Graph_Term
    for i in range(eval.shape[0]):
        for j in range(len(Graph_Terms)):
            Graph = np.zeros(eval.shape[1:3])

            # Extract the required data for plotting
            for k in range(eval.shape[1]):
                for l in range(eval.shape[2]):
                    Graph[k, l] = eval[i, k, l, Graph_Terms[j] + 4]

            # Create the figure and axes for plotting
            fig = plt.figure()
            ax = fig.add_axes([0.12, 0.12, 0.8, 0.8])
            fig.canvas.manager.set_window_title('Algorithm Comparison of Learning Percentage')

            X = np.arange(len(Learn_Per))
            plt.bar(X + 0.00, Graph[:, 0], color='#f77f00', width=0.10, label=Algorithm[0])
            plt.bar(X + 0.15, Graph[:, 1], color='#8ac926', width=0.10, label=Algorithm[1])
            plt.bar(X + 0.30, Graph[:, 2], color='#8f2d56', width=0.10, label=Algorithm[2])
            plt.bar(X + 0.45, Graph[:, 3], color='#219ebc', width=0.10, label=Algorithm[3])
            plt.bar(X + 0.60, Graph[:, 4], color='k', width=0.10, label=Algorithm[4])
            plt.gca().spines['top'].set_visible(False)
            plt.gca().spines['right'].set_visible(False)
            plt.gca().spines['left'].set_visible(True)
            plt.gca().spines['bottom'].set_visible(True)
            plt.xticks(X + 0.25, ['35', '45', '55', '65'], fontname="Arial", fontsize=12,
                       fontweight='bold', color='k')
            plt.xlabel('Learning Percentage', fontname="Arial", fontsize=12, fontweight='bold', color='k')
            plt.ylabel(Terms[Graph_Terms[j]], fontname="Arial", fontsize=12, fontweight='bold', color='k')
            plt.yticks(fontname="Arial", fontsize=12, fontweight='bold', color='#35530a')
            dot_markers = [plt.Line2D([2], [2], marker='s', color='w', markerfacecolor=color, markersize=10) for color
                           in ['#f77f00', '#8ac926', '#8f2d56', '#219ebc', 'k']]
            plt.legend(dot_markers, Algorithm, loc='upper center', bbox_to_anchor=(0.5, 1.12), fontsize=10,
                       frameon=False, ncol=3)

            plt.grid(axis='y')
            plt.tight_layout()
            path = "./Results/%s_Alg_line.png" % (Terms[Graph_Terms[j]])
            plt.savefig(path)
            plt.show()

            fig = plt.figure()
            ax = fig.add_axes([0.12, 0.12, 0.8, 0.8])
            fig.canvas.manager.set_window_title('Method Comparison of Learning Percentage')
            X = np.arange(len(Learn_Per))
            plt.bar(X + 0.00, Graph[:, 5], color='#9e2a2b', width=0.10, label=Classifier[0])
            plt.bar(X + 0.15, Graph[:, 6], color='#9b5de5', width=0.10, label=Classifier[1])
            plt.bar(X + 0.30, Graph[:, 7], color='#219ebc', width=0.10, label=Classifier[2])
            plt.bar(X + 0.45, Graph[:, 8], color='#f77f00', width=0.10, label=Classifier[3])
            plt.bar(X + 0.60, Graph[:, 4], color='#8ac926', width=0.10, label=Classifier[4])
            # Remove axes outline
            plt.gca().spines['top'].set_visible(False)
            plt.gca().spines['right'].set_visible(False)
            plt.gca().spines['left'].set_visible(True)
            plt.gca().spines['bottom'].set_visible(True)
            # Customizations for the plot
            plt.xticks(X + 0.25, ['35', '45', '55', '65'], fontname="Arial", fontsize=12,
                       fontweight='bold', color='k')
            plt.xlabel('Learning Percentage', fontname="Arial", fontsize=12, fontweight='bold', color='k')
            plt.ylabel(Terms[Graph_Terms[j]], fontname="Arial", fontsize=12, fontweight='bold', color='k')
            plt.yticks(fontname="Arial", fontsize=12, fontweight='bold', color='#35530a')
            dot_markers = [plt.Line2D([2], [2], marker='s', color='w', markerfacecolor=color, markersize=10) for color
                           in ['#9e2a2b', '#9b5de5', '#219ebc', '#f77f00', '#8ac926']]
            plt.legend(dot_markers, Classifier, loc='upper center', bbox_to_anchor=(0.5, 1.12), fontsize=10,
                       frameon=False, ncol=3)
            plt.grid(axis='y')
            plt.tight_layout()
            path = "./Results/%s_Mod_line.png" % (Terms[Graph_Terms[j]])
            plt.savefig(path)
            plt.show()


if __name__ == '__main__':
    plotConvResults()
    Plot_ROC_Curve()
    plot_results()
    Table()
