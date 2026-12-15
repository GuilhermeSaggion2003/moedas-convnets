# Classificação Automática de Moedas Brasileiras com Redes Neurais Convolucionais (ConvNets)

Projeto desenvolvido para a disciplina de **Deep Learning / Reconhecimento Visual (UFSCar)**, investigando a classificação automática das cinco denominações ativas do Real brasileiro (`5¢`, `10¢`, `25¢`, `50¢` e `100¢` / R$ 1,00) com foco em aplicações assistivas para pessoas com deficiência visual ou baixa visão.

## Estrutura do Repositório

- `classificacao-moedas2-final.ipynb`: Notebook completo com o pipeline de particionamento estratificado, *data augmentation*, treinamento/ajuste fino (*fine-tuning*), avaliação no conjunto de teste, *benchmark* de latência (`batch_size=1`), estudo de ablação de resolução (`224×224` vs. `128×128`), mapas de calor **Grad-CAM** e análise de casos de falha.
- `Relatório final.pdf`: Artigo técnico final no formato CVPR 2026.
- `relatório-dados/`: Figuras finais em alta resolução (`final_figures/*.png`) e tabelas de métricas consolidadas (`metrics/*.csv`).
- `requirements.txt`: Dependências Python necessárias para execução.

> **Nota:** As pastas `data/` (imagens do dataset `br-coins`) e `reports/checkpoints/` (pesos `.pt`) são ignoradas pelo `.gitignore` para manter o repositório leve e compatível com os limites do GitHub.

## Resultados Principais (Conjunto de Teste — 462 imagens)

| Configuração | Acurácia Top-1 (%) | Macro F1 (%) | Parâmetros (M) | Tamanho (MB) | Latência CPU (ms) | Latência GPU (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (224×224)** *(Baseline)* | **98,92** | **98,93** | 11,179 | 42,72 | 32,11 | 4,95 |
| **ShuffleNetV2 1.0× (224×224)** | 96,32 | 96,35 | **1,259** | **4,97** | 20,89 | 6,44 |
| **MobileNetV3-Large (224×224)** | 96,10 | 96,16 | 4,208 | 16,26 | 21,29 | 6,25 |
| **ResNet-18 (128×128)** | 98,48 | 98,50 | 11,179 | 42,72 | 15,17 | 3,86 |
| **MobileNetV3-Large (128×128)** | 95,45 | 95,48 | 4,208 | 16,26 | 13,39 | 6,19 |
| **ShuffleNetV2 1.0× (128×128)** | 95,45 | 95,47 | **1,259** | **4,97** | **11,66** | 6,37 |

## Como Reproduzir

1. **Clonar o repositório e instalar dependências:**
   ```bash
   git clone https://github.com/SEU_USUARIO/moedas-convnets.git
   cd moedas-convnets
   pip install -r requirements.txt
   ```
2. **Dataset (`br-coins`):** Baixe o conjunto *Brazilian Coins (`br-coins`)* e coloque as imagens brutas em `data/raw/`. O notebook realiza automaticamente o particionamento estratificado (`70%` treino / `15%` validação / `15%` teste, `seed=42`) em `data/processed/`.
3. **Executar o notebook:** Abra `classificacao-moedas2-final.ipynb` no Jupyter, Google Colab ou Kaggle (GPU T4 recomendada para o treino completo de 15 épocas).

## Referências

- He et al. (2016) — *Deep Residual Learning for Image Recognition* (CVPR)
- Howard et al. (2019) — *Searching for MobileNetV3* (ICCV)
- Ma et al. (2018) — *ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design* (ECCV)
- Selvaraju et al. (2017) — *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization* (ICCV)
- `torchvision.models` — PyTorch / TorchVision
- Dataset *Brazilian Coins (`br-coins`)*
