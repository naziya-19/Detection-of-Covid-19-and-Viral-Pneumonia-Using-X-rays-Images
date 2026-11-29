# ShallowNet for chest X-ray classification

How well can a CNN with just **11,531 trainable parameters** distinguish COVID-19, viral pneumonia, and normal chest X-rays? On this project's **1,213-image test set**, ShallowNet reached **95.96% accuracy** with a custom activation function. The same architecture with ReLU reached **90%**.

[Open the notebook](mainFinal.ipynb) · [Read the project paper](paper.pdf) · [Get the dataset](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)

![ShallowNet architecture showing four convolution and pooling stages, a dense classifier, and example chest X-rays from the three dataset classes.](assets/shallownet-architecture.jpg)

## What changed inside the model?

ShallowNet takes a **128 × 128** image with three channels. Four convolutional blocks use **8, 16, 32, and 16 filters**, respectively. Max pooling after each convolution reduces the spatial dimensions from 128 × 128 to 32 × 32, 8 × 8, 2 × 2, and finally 1 × 1. That leaves just **16 features** for a 16-unit tanh layer and a three-class softmax output. [See the layer shapes, kernels, and parameter counts](assets/shallownet-layers.png).

The experiment changes the activation in the convolutional layers. Like ReLU, the custom function returns zero for negative inputs. For positive inputs, it approaches one as the input grows.

$$
f(x) = \max\!\left(0,\frac{x}{x + e^{-x}}\right)
$$

## Results

| Model | Reported accuracy |
| --- | ---: |
| **ShallowNet with custom activation** | **95.96%** |
| ShallowNet with ReLU | 90% |
| VGG16 | 84% |
| AlexNet | 72% |

The activation comparison gives the clearest result within this experiment. Changing the activation in ShallowNet corresponded to a **5.96 percentage-point** difference in test accuracy. The per-class scores also show what the overall accuracy hides. COVID-19 had the lowest recall, while the largest class, normal, had the highest.

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| COVID-19 | 93% | 92% | 93% |
| Viral pneumonia | 94% | 94% | 94% |
| Normal | 97% | 97% | 97% |

The paper reports the baseline comparisons in Table 3 and the activation comparison and class-level scores in Section 6.2 and Table 4. These results describe performance on the study's held-out images. Performance in a new hospital or patient population would require independent evaluation. [Read the evaluation](paper.pdf#page=11).

## Data and training

The experiment used **15,153 images** from three classes in the COVID-19 Radiography Database. The source database also contains a separate lung-opacity category, which the study excluded. [Dataset and original citations](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database).

| Dataset label | Training | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| COVID-19 | 3,254 | 73 | 289 | 3,616 |
| Viral pneumonia | 1,210 | 27 | 108 | 1,345 |
| Normal | 9,172 | 204 | 816 | 10,192 |
| **Total** | **13,636** | **304** | **1,213** | **15,153** |

The paper describes training with **Adam**, an initial learning rate of **0.0006**, a **batch size of 32**, and early stopping. The reported run lasted **21 epochs**.

## Explore the notebooks

1. Open [mainFinal.ipynb](mainFinal.ipynb) in Jupyter to explore the final notebook. To run it locally, first download and extract the dataset, then update the paths in the data-loading cells to match your machine.
2. Use the chest X-ray images from the COVID-19, viral pneumonia, and normal folders. Check the label mapping in the notebook before interpreting predictions.
3. Open [main-VGG16.ipynb](main-VGG16.ipynb) for the VGG16 experiment. The repository also includes [main.ipynb](main.ipynb) and [mainFinal copy.ipynb](mainFinal%20copy.ipynb).

## Project team

Shubham Dodia, Naziya Mahimkar, Yashraj Patil, Harshada Navale, and Mohsin Miyaji. [*A Novel Lightweight Model for the Detection of COVID-19 and Other Lung Diseases*](paper.pdf).
