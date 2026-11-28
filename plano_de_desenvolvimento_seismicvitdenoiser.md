# Plano de Desenvolvimento e Experimentos: `SeismicViTDenoiser`

## 1. Visão Geral e Objetivo

Desenvolver e avaliar um modelo de Machine Learning baseado em **Vision Transformer (`SeismicViTDenoiser`)** para **atenuação de ruído sísmico 2D e processamento de informação geofísica**, investigando o poder de generalização da arquitetura ao variar conjuntos de dados (do domínio sintético para dados sísmicos reais).

O foco central do estudo é equilibrar a redução de ruído com a **preservação física do sinal geológico** (continuidade lateral de refletores, falhas, polaridade e banda de frequência útil), evitando vazamento de sinal (*signal leakage*) para o resíduo.

## 2. Arquitetura Proposta: `SeismicViTDenoiser`

O modelo opera sobre janelas sísmicas 2D no formato `(B, 1, H, W)` (amostras de tempo/profundidade $\times$ traços) e combina três pilares:

1. **Tokenização Configurável por *Patches*:**

   * Projeção linear via `Conv2d` com `kernel_size = stride = patch_size` (testando `patch_size` em `{4, 8, 16}`).

   * *Embeddings* posicionais 2D aprendidos (`trunc_normal_`, `std=0.02`) para preservar a geometria vertical (tempo/profundidade) e horizontal (traços).

2. **Condicionamento ao Nível de Ruído (AdaLN-Zero):**

   * `SinusoidalNoiseEmbedding`: codifica o nível escalar de ruído ($\sigma$ ou $1/\text{SNR}$) com escala `log1p` e MLP de 2 camadas (GELU).

   * Blocos Transformer *pre-norm* com **Adaptive LayerNorm (AdaLN)** modulando deslocamento e escala (`shift1`, `scale1`, `shift2`, `scale2`), inicializados em zero para estabilidade no treinamento.

3. **Aprendizado Residual Global:**

   * Reconstrução dos tokens para o domínio 2D (`pred_noise`) e cálculo da saída filtrada como:
     

     $$
     x_{\text{denoised}} = x_{\text{noisy}} - \hat{\epsilon}(x_{\text{noisy}}, \sigma)
     $$

   * Prever o ruído em vez do sinal limpo do zero preserva melhor a fase da *wavelet* e os detalhes estruturais finos.

## 3. Estrutura do Repositório (GitHub)

```
seismic-vit-denoiser/
├── configs/                 # Arquivos YAML (patch_size, depth, lr, datasets)
├── data/                    # Loaders (Hugging Face, SEG-Y via segyio) e normalização
├── models/
│   ├── vit_denoiser.py      # Implementação do SeismicViTDenoiser (AdaLN + residual)
│   └── baselines.py         # CNN leve (U-Net/DnCNN) e filtro clássico (passa-banda/SVD)
├── training/
│   ├── pretrain.py          # Treinamento no domínio sintético
│   └── finetune.py          # Transfer learning / adaptação para dados reais
├── evaluation/
│   ├── metrics.py           # Mediana de SNR, PSNR, SSIM e espectro FFT
│   └── visualize.py         # Gráficos individuais (ruidoso, limpo, resíduo, FFT)
├── scripts/                 # Scripts Bash / Slurm para varredura de experimentos
└── README.md                # Documentação, instalação e reprodução dos resultados

```

## 4. Datasets Públicos e Pré-processamento

### Conjuntos Recomendados

* **Sintético Base:** `porestar/seismicfoundationmodel-denoise` (Hugging Face) e/ou **Marmousi2** (`SEG-Y`) — fornecem *ground truth* limpo com estruturas complexas (falhas, dobras e camadas finas).

* **Sintético com Ruído Real (Brasil):** **Swell Noise Benchmark (Barros et al., Petrobras/COPPE-UFRJ)** — combina modelos sintéticos (*Marmousi*, *SEAM*) com ruído real de aquisição marinha (*swell noise*), disponível abertamente no Harvard Dataverse (`DOI: 10.7910/DVN/EXOCYD`, `arXiv:2410.08231`).

* **Dados de Campo Reais — Brasil (Prioritário):** **REATE / ANP–CPRM (`reate.cprm.gov.br/anp`)**, com destaque para levantamentos sísmicos 2D/3D pós-empilhamento em `SEG-Y` da **Bacia Potiguar (Onshore/RN)** (além de Recôncavo, Tucano, Sergipe-Alagoas e Tacutu), e dados marítimos públicos do **BDEP/ANP** (Campos, Santos, Potiguar-Mar, Jequitinhonha) via cessão acadêmica (Res. ANP nº 889/2022).

* **Dados de Campo Reais — Internacionais (Validação Cruzada):** `porestar/seismicfoundationmodel-denoise-field` (Hugging Face) e linhas 2D (*inlines*/*crosslines*) de volumes abertos em `SEG-Y` (**F3 Netherlands**, **Volve**, **Penobscot** ou **Parihaka**).

### Regras de Pré-processamento

* **Normalização por janela:** Normalizar cada janela 2D de forma independente (desvio padrão ou valor máximo absoluto) para mitigar diferenças de ganho/escala entre levantamentos.

* **Separação sem vazamento:** Dividir treino, validação e teste por *inline*/levantamento, nunca misturando *patches* sobrepostos entre conjuntos.

* **Diversidade de ruído no pré-treino:** Combinar ruído gaussiano em múltiplos níveis de SNR com ruído colorido ou trechos de ruído real de aquisição.

## 5. Fases de Execução e Plano Experimental

### Fase 1: Infraestrutura e *Pipeline* de Dados

* Implementar os *loaders* para Hugging Face e `segyio`, padronizando o recorte em janelas `128x128` e sementes fixas (PyTorch, NumPy e Python).

* Exportar logs estruturados em CSV para todas as execuções.

### Fase 2: Arquitetura e *Baselines* Controlados

* Validar o `SeismicViTDenoiser` (dimensões, contagem de parâmetros e uso de memória) para diferentes `patch_size`.

* Implementar dois *baselines* sob exatamente os mesmos dados:

  1. **Filtro clássico:** Passa-banda ou SVD.

  2. **Rede convolucional leve:** U-Net ou DnCNN com orçamento de parâmetros equivalente ao ViT.

### Fase 3: Pré-treino Sintético e Estudos de Ablação

* Treinar os modelos no domínio sintético usando `SmoothL1Loss` sobre o resíduo (`pred_noise` vs. `x_noisy - x_clean`), com opção de termo auxiliar de consistência espectral/gradiente.

* **Ablação 1 (`patch_size`):** Comparar `4`, `8` e `16` avaliando o compromisso entre nitidez de refletores finos e custo computacional da atenção.

* **Ablação 2 (Condicionamento):** Comparar o ViT com AdaLN contra a versão sem condicionamento ao nível de ruído.

### Fase 4: Generalização *Cross-Dataset* e *Transfer Learning*

Avaliar a robustez frente ao *domain shift* nos quatro cenários abaixo:

| Cenário | Domínio de Treino | Domínio de Teste | Adaptação | Objetivo | 
| ----- | ----- | ----- | ----- | ----- | 
| **In-Distribution** | Sintético A (ex.: Marmousi / HF Synth) | Sintético A (*holdout*) | Nenhuma | Estabelecer referência superior | 
| **Cross-Synthetic** | Sintético A | Sintético B (ex.: SEAM) | *Zero-shot* | Medir generalização estrutural | 
| **Sintético → Real (*Zero-Shot*)** | Sintético A | Campo BR (REATE Bacia Potiguar / Swell Noise / F3 / HF Field) | *Zero-shot* | Quantificar o *domain shift* bruto | 
| **Sintético → Real (*Fine-Tuning*)** | Sintético A | Campo BR (Swell Noise Barros et al. / REATE / HF Field) | *Fine-tuning* (LR baixo + congelamento de blocos iniciais) | Medir ganho com *transfer learning* | 

### Fase 5: Diagnósticos, Métricas e Entregáveis

* **Estatística robusta:** Reportar a **mediana** de **SNR, PSNR e SSIM** entre as janelas de teste para evitar distorção por *outliers*.

* **Inspeção do resíduo (`entrada - saída`):** Verificar se o resíduo contém apenas ruído incoerente ou se houve remoção indevida de refletores geológicos (*signal leakage*).

* **Análise espectral (FFT):** Comparar o espectro médio de amplitude antes e depois do *denoising* para confirmar a preservação da banda útil do sinal.

* **Visualizações:** Gerar figuras individuais e limpas para entrada ruidosa, saída filtrada, seção residual e espectro FFT, acompanhadas de análise de casos limite.

## 6. Referências Teóricas de Base

* **Zhao et al. (2026)** — *Seismic random noise attenuation with diffusion transformer*: base para uso de atenção global sobre *patches* e condicionamento em *denoising* sísmico.

* **Meng et al. (2022)** — *Seismic Random Noise Attenuation Based on Non-IID Pixel-Wise Gaussian Noise Modeling* (*IEEE TGRS*): referência para modelagem de ruído não-IID, treino em *Marmousi* e comparação U-Net/DnCNN em dados de campo.

* **Barros et al.** — *A Real Benchmark Swell Noise Dataset for Performing Seismic Data Denoising via Deep Learning*: fundamenta a combinação de sintéticos (*Marmousi*, *SEAM*) com ruído real de aquisição (*swell noise*).

* **Russell et al. (2026)** — *Denoising Teleseismic Data for Deep Earth Studies Using a Supervised Deep-Learning Auto-Encoder* (*JGR: Solid Earth*): base conceitual para separação sinal/ruído e *transfer learning* entre domínios sísmicos.