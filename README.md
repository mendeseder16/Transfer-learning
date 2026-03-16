# Transfer-learning

Transfer Learning (Aprendizagem por Transferência) é a técnica mais eficiente para Deep Learning hoje, pois utilizamos o "conhecimento" de redes gigantes (como a VGG16 ou ResNet50) pré-treinadas no ImageNet para resolver problemas específicos com poucos dados. 
Como você mencionou o uso do Google Colab, aqui está o roteiro lógico e o código essencial para implementar esse projeto usando TensorFlow/Keras.

1. Estrutura do Dataset no Google Drive
Para facilitar, organize suas fotos (ex: "Leões" vs "Tigres") nesta estrutura dentro de uma pasta no seu Drive:
dataset/
train/ (Fotos para treino: classe_a, classe_b)
validation/ (Fotos para teste/validação: classe_a, classe_b)

3. Implementação em Python (Colab)
python
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. Configurações Iniciais
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# 2. Carregando a Base de Dados (Substitua pelo seu caminho no Drive)
# data_dir = '/content/drive/MyDrive/seu_dataset'
# Aqui usamos um exemplo genérico de gerador

train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=20, horizontal_flip=True)
val_datagen = ImageDataGenerator(rescale=1./255)

# 3. Transfer Learning com VGG16

# 'include_top=False' remove a última camada de classificação original (1000 classes)
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Congelamos os pesos da rede pré-treinada para não alterá-los
base_model.trainable = False

# 4. Criando o novo "Topo" da Rede

model = models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid') # 'sigmoid' para 2 classes (binário)
])

# 5. Compilação
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

model.summary()


Por que isso funciona?
Extração de Características: As primeiras camadas da VGG16 já sabem identificar bordas, texturas e formas complexas.

Economia de Tempo: Treinar uma rede do zero exigiria milhares de imagens e dias de processamento. 

Com Transfer Learning, você consegue resultados excelentes com 50 a 100 imagens por classe em poucos minutos. 

Dica de Expert no Colab:

Não esqueça de ativar a GPU (Ambiente de Execução -> Alterar tipo de ambiente de execução -> GPU). Isso acelerará o treinamento em até 10x. 

