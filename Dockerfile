# Use a imagem base oficial do Miniconda
FROM continuumio/miniconda3:latest

# Atualiza o sistema e instala dependências básicas
RUN apt-get update && apt-get install -y \
    libnss3 \
    libatk-bridge2.0-0 \
    libcups2 \
    libxcomposite1 \
    libxdamage1 \
    libxfixes3 \
    libxrandr2 \
    libgbm1 \
    libxkbcommon0 \
    libpango-1.0-0 \
    libcairo2 \
    libasound2 \
    build-essential \
    xvfb \
    libgtk-3-0 \
    libxss1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Cria e ativa um ambiente Conda chamado "pyoperon_env"
RUN conda create -n pyoperon_env python=3.14 -y

# Instala o pyoperon e JupyterLab no ambiente conda
RUN conda run -n pyoperon_env pip install numpy==2.4.6 scipy==1.17.1 pandas==3.0.3 scikit-learn==1.9.0 matplotlib==3.10.9 tqdm==4.68.3 sympy==1.14.0 plotly==6.8.0 pyoperon==0.6.1 pysr==1.5.10 jupyterlab ipywidgets spyder-kernels

# Adiciona o comando para ativar o ambiente ao bashrc
RUN echo "conda activate pyoperon_env" >> ~/.bashrc

# Define o ambiente ativo ao iniciar o container
ENV PATH=/opt/conda/envs/pyoperon_env/bin:$PATH

# Expõe a porta para o JupyterLab
EXPOSE 8888

RUN jupyter server --generate-config

# Configura onetime token
ARG TOKEN=capeta
RUN mkdir -p $HOME/.jupyter/
RUN if [ $TOKEN!=-1 ]; then echo "c.NotebookApp.token='$TOKEN'" >> $HOME/.jupyter/jupyter_notebook_config.py; fi

# Define o diretório de trabalho no container
WORKDIR /workspace

# Comando padrão para iniciar o JupyterLab
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]