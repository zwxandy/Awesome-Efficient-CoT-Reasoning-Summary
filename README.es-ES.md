# Resumen Increíble de Razón Eficiente con Cadena de Pensamiento (CoT)

🔥 ¡Recientemente, la cadena de pensamiento (CoT) se ha convertido en una técnica crucial para un razonamiento preciso y explicable en los grandes modelos de lenguaje (LLM)! DeepSeek-R1 y OpenAI o1 demuestran una potente capacidad de razonamiento con CoT.

✅ Muchos esfuerzos de investigación han tratado de generar pensamientos más largos y detallados antes de generar la respuesta final (la figura siguiente muestra la evidencia simple de que CoT se alarga).

👀 Podemos observar que los pasos de razonamiento redundantes son muy comunes. ¡También se ha encontrado recientemente el fenómeno de sobrepensamiento en CoT, que puede mejorarse aún más!

❓ ¿Cómo comprimir eficientemente y eficazmente los CoTs o generar directamente CoTs concisos durante la inferencia mientras se mantiene el rendimiento del razonamiento es un tema importante!

🎯 En este repositorio, documente los temas calientes de razonamiento eficiente con CoT, y más importante aún, también resumí las principales contribuciones o métodos de estos trabajos.

😊 Si me olvido de incluir algún artículo importante, por favor avíseme y lo incluiré lo antes posible. Mantendré activamente el repositorio para nuestro brainstorming en este campo.

![imagen](https://github.com/zwxandy/Efficient-CoT-Reasoning/blob/main/long_cot.png)

## Contenido
* [Encuesta Reciente](#encuesta-reciente)
* [Compresión de CoT guiada por prompts](#compresión-de-cot-guiada-por-prompts)
* [Razonamiento en espacio latente](#razonamiento-en-espacio-latente)
* [Compresión de CoT intraído durante el entrenamiento](#compresión-de-cot-intraído-durante-el-entrenamiento)
* [Compresión de CoT durante la inferencia](#compresión-de-cot-durante-la-inferencia)
* [Análisis de la compresión de CoT](#análisis-de-la-compresión-de-cot)
* [Cadena de Modelos](#cadena-de-modelos)


## Encuesta Reciente
* [¡Para dejar de sobrepensar: una encuesta sobre el razonamiento eficiente para grandes modelos de lenguaje](https://arxiv.org/pdf/2503.16419), arXiv 2025.3.20, [repo](https://github.com/Eclipsess/Awesome-Efficient-Reasoning-LLMs)
* [Aprovechando la economía del razonamiento: una encuesta sobre el razonamiento eficiente para grandes modelos de lenguaje](https://arxiv.org/pdf/2503.24377v1), arXiv 2025.3.31, [repo](https://github.com/DevoAllen/Awesome-Reasoning-Economy-Papers)
* [Modelos de razonamiento eficiente: una encuesta](https://arxiv.org/pdf/2504.10903), arXiv 2025.4.15, [repo](https://github.com/fscdc/Awesome-Efficient-Reasoning-Models)
* [Razonamiento multimodal de cadena de pensamiento: una encuesta integral](https://arxiv.org/pdf/2503.12605), arXiv 2025.3.23, [repo](https://github.com/yaotingwangofficial/Awesome-MCoT)


## Compresión de CoT guiada por prompts

> Este método utiliza directamente prompts (o ejemplos few-shot) para guiar a los LLM a generar CoTs concisos. No requiere entrenamiento del modelo, pero puede sufrir de mala interpretabilidad, una proporción limitada de compresión de CoT y un rendimiento de razonamiento deficiente.

| Título | Publicación | Código | Método |
|----|----|----|----|
| [Sincronía de Pensamientos: Mejorando el CoT de LLM con la Resolución Mínima Libre](https://arxiv.org/pdf/2504.09566) | arXiv 2025.4.13 | [código](https://github.com/dlMARiA/Syzygy-of-thoughts) | Sincronía de Pensamientos (SoT) es un marco de razonamiento inspirado en la Resolución Mínima Libre (MFR), que descompone sistemáticamente problemas complejos en subproblemas mínimamente lógicos y completos mediante la introducción de cadenas de pensamiento auxiliares interrelacionadas. |
| [Cadena de Borradores: Pensar más rápido escribiendo menos](https://arxiv.org/pdf/2502.18600) | arXiv 2025.2.25 | [código](https://github.com/sileix/chain-of-draft) | Utilizar el prompt "con 5 palabras como máximo". |
| [Esqueleto-de-Pensamiento: Guiando la generación paralela eficiente en LLM](https://arxiv.org/pdf/2307.15337) | ICLR 2024 | [código](https://github.com/imagination-research/sot) | Utilizar prompts para generar el esqueleto y luego completar cada punto en paralelo. Entrenar un router para decidir qué pregunta usar SoT. |
| [Boceto-de-Pensamiento: Razonamiento eficiente en LLM con bocetos adaptativos inspirados en la cognición](https://arxiv.org/pdf/2503.05179) | arXiv 2025.3.7 | [código](https://github.com/SimonAytes/SoT) | Diseñar un método de prompting con 3 paradigmas y entrenar un router para seleccionarlos. |
| [Romper la Cadena: Los modelos de lenguaje grandes pueden ser razonadores con atajos](https://arxiv.org/pdf/2406.06580v1) | arXiv 2024.6.4 | x | Proponer estrategias de prompting en zero-shot para fomentar el uso de atajos. Introducir ShortcutQA, un conjunto de datos diseñado para evaluar el razonamiento a través de atajos. |
| [Razonamiento eficiente en LLM consciente del presupuesto de tokens](https://arxiv.org/pdf/2412.18547) | arXiv 2025.2.17 | [código](https://github.com/GeniusHTX/TALE) | Utilizar un LLM para estimar el presupuesto óptimo de CoT y luego usar prompts para generar CoTs más cortos. |
| [¿Qué tan bien los LLM comprimen su propia Cadena de Pensamiento? Un enfoque basado en complejidad de tokens](https://arxiv.org/pdf/2503.01141) | arXiv 2025.3.3 | [código](https://github.com/Compressed-CoT/compressed-cot) | Encontrar la relación entre la longitud del CoT y la precisión, y existe una Cadena de Pensamiento intrínseca más corta para resolver satisfactoriamente cada tarea. |
| [Refinamiento guiado por perplexidad paso a paso para razonamiento eficiente de Cadena de Pensamiento en LLM](https://arxiv.org/pdf/2502.13260) | arXiv 2025.2.28 | x | Utilizar PPL para identificar pasos de razonamiento críticos. Refinar ejemplos de demostración en CoT few-shot o entrenar el modelo usando ejemplos seleccionados que incluyan solo pasos críticos. |

## Razonamiento en espacio latente

> Este método realiza directamente el proceso de razonamiento en el espacio latente en lugar de tokens discretos de CoT. Puede ser muy eficiente para ahorrar tokens, pero puede ser más difícil de entrenar y carece de supervisión de tokens inmediatos de CoT durante el entrenamiento con predicción del siguiente token.

| Título | Publicación | Código | Método |
|----|----|----|----|
| [CODI: Comprimir Cadena de Pensamiento en Espacio Continuo mediante Auto-distilación](https://arxiv.org/pdf/2502.21074) | arXiv 2025.2.28 | x | Utilizar el método estándar de CoT para supervisar el razonamiento latente con la distilación del estado oculto. |
| [SoftCoT: Cadena de Pensamiento suave para razonamiento eficiente con LLM](https://arxiv.org/pdf/2502.12134) | arXiv 2025.2.17 | x | Utilizar un pequeño modelo para generar algunos tokens latentes como pensamientos iniciales para la inferencia del LLM. Entrenar una capa de proyección lineal para alinear el espacio de representaciones entre ambos modelos.  |
| [Razonamiento eficiente con Pensamiento Oculto](https://arxiv.org/pdf/2501.19201) ![imagen](https://img.shields.io/badge/Multimodal-naranja) | arXiv 2025.1.31 | [código](https://github.com/shawnricecake/Heima) | Para LLM multimodales, diseñar un Encoder para condensar cada CoT intermedio en un solo token de pensamiento. También diseñar un Decoder para reconstruir procesos de razonamiento que se asemejen mucho a los CoTs originales. |
| [Razonamiento con Pensamientos Latentes: Sobre el poder de los Transformadores en bucle](https://arxiv.org/pdf/2502.17416) ![imagen](https://img.shields.io/badge/Looped_Transformer-azul) | ICLR 2025 | x | Utilizar un Transformador en bucle para generar pensamientos latentes y simular el razonamiento CoT. Puede ahorrar parámetros pero aún requiere el mismo FLOPS total para lograr un rendimiento similar con múltiples bucles. |
| [Mejorar el razonamiento auto-regresivo de Cadena de Pensamiento mediante razonamiento alineado con bucle](https://arxiv.org/pdf/2502.08482) ![imagen](https://img.shields.io/badge/Looped_Transformer-azul) | arXiv 2025.2.12 | [código](https://github.com/qifanyu/RELAY) | Primero entrenar un Transformador en bucle (3 capas Bert) con alineación explícita de CoT en cada iteración. Luego usar el modelo en bucle para generar nuevos datos y mejorar el modelo auto-regresivo CoT (3 capas decoder) para la generalización de longitud. Sin embargo, el modelo usado en este trabajo es demasiado pequeño. |

## Compresión de CoT intraído durante el entrenamiento

> Sin la intervención durante la inferencia, este método intraíza CoTs más cortos durante el entrenamiento. Durante la inferencia, los LLM pueden generar automáticamente CoTs más concisos. Sin embargo, cómo construir eficientemente conjuntos de entrenamiento efectivos con CoTs cortos no es fácil.

| Título | Publicación | Código | Método |
|----|----|----|----|
| [C3oT: Generar Cadena de Pensamiento más corta sin comprometer la efectividad](https://arxiv.org/pdf/2412.11664) | AAAI 2025 | x | Para construir el conjunto de entrenamiento, usar GPT-4 para comprimir CoT, y emparejar prompts "largo/corto" con CoTs originales/comprimidos. |
| [TokenSkip: Compresión de Cadena de Pensamiento controlable en LLM](https://arxiv.org/pdf/2502.12067) | arXiv 2025.2.17 | [código](https://github.com/hemingkx/TokenSkip) | Utilizar un modelo bidireccional para comprimir CoTs con diferentes proporciones de compresión, y emparejar los prompts (añadidos con proporciones de compresión) con CoTs comprimidos.  |
| [Razonamiento eficiente en LLM consciente del presupuesto de tokens](https://arxiv.org/pdf/2412.18547) | arXiv 2025.2.17 | [código](https://github.com/GeniusHTX/TALE) | Utilizar un algoritmo de búsqueda para estimar el presupuesto óptimo de CoT y luego usar prompts para generar CoTs más cortos. Usar SFT o DPO para entrenar el LLM. |
| [LightThinker: Compresión paso a paso de Pensamientos](https://arxiv.org/pdf/2502.15589) | arXiv 2025.2.21 | [código](https://github.com/zjunlp/LightThinker) | Comprimir dinámicamente pensamientos intermedios durante el razonamiento. Esto se logra entrenando el modelo sobre cuándo y cómo realizar la compresión mediante construcción de datos, mapificando estados ocultos a tokens de núcleo condensados. |
| [CoT-Valve: Afinación de Cadena de Pensamiento con longitud comprimible](https://arxiv.org/pdf/2502.09601) | arXiv 2025.2.13 | [código](https://github.com/horseee/CoT-Valve) | Entrenar pesos LoRA adicionales para controlar la proporción de compresión de CoT con un hiperparámetro α. |
| [Autoentrenamiento induce razonamiento conciso en modelos de lenguaje grandes](https://arxiv.org/pdf/2502.20122) | arXiv 2025.2.28 | [código](https://github.com/TergelMunkhbat/concise-reasoning) | Afinar LLM utilizando caminos de razonamiento concisos auto-generados mediante muestreo best-of-N y condicionamiento few-shot. |
| [Refinamiento guiado por perplexidad paso a paso para razonamiento eficiente de Cadena de Pensamiento en LLM](https://arxiv.org/pdf/2502.13260) | arXiv 2025.2.28 | x | Utilizar PPL para identificar pasos de razonamiento críticos. Refinar ejemplos de demostración en CoT few-shot o entrenar el modelo usando ejemplos seleccionados que incluyan solo pasos críticos. |
| [¿Pueden los modelos de lenguaje aprender a saltar pasos?](https://arxiv.org/pdf/2411.01855) | NeurIPS 2024 | [código](https://github.com/tengxiaoliu/LM_skip) | Entrenar iterativamente modelos para generar caminos de razonamiento más cortos y precisos. |
| [O1-Pruner: Afinación para podar razonamiento estilo O1](https://arxiv.org/pdf/2501.12570) | arXiv 2025.1.29 | [código](https://github.com/StarDewXXX/O1-Pruner) | Dos observaciones: 1) la relación entre longitud y precisión varía significativamente entre problemas, y alta precisión a menudo persiste en longitudes más cortas; 2) existe una tendencia consistente donde longitudes de respuesta más cortas se asocian a tasas de precisión promedio más altas. Utilizar pre-muestreo para cada pregunta y luego usar ajuste estilo RL para fomentar que el modelo genere procesos de razonamiento más cortos.  |
| [ThinkPrune: Podar Cadena de Pensamiento larga de LLM mediante aprendizaje por refuerzo](https://arxiv.org/pdf/2504.01296) | arXiv 2025.4.2 | [código](https://github.com/UCSB-NLP-Chang/ThinkPrune) | Seguir el algoritmo de RL de DeepSeek-R1, agregar recompensa/penalización por longitud adicional para recortar CoT durante el entrenamiento.  |


## Compresión de CoT durante la inferencia

> Este método busca comprimir los procesos de CoT durante la inferencia, pero puede sufrir de cálculos adicionales para identificar CoTs redundantes.

| Título | Publicación | Código | Método |
|----|----|----|----|
| [Exploración conductora basada en entropía para razonamiento multimodal](https://arxiv.org/pdf/2503.15848) | arXiv 2025.3.20 | x | Utilizar la entropía de pasos de razonamiento para seleccionar si aprofundizar, expandir o detener la exploración. |
| [Decodificación eficiente de larga duración con atención esparsa consciente del razonamiento](https://arxiv.org/pdf/2502.11147) | arXiv 2025.2.16 | x | Identificar un nuevo patrón de atención durante la fase de decodificación de tareas de razonamiento, similar a la compresión de KV cache como H2O. |
| [φ-Decodificación: Muestreo adaptativo de visión anticipada para exploración y explotación equilibradas en inferencia](https://arxiv.org/pdf/2503.13288) | arXiv 2025.3.17 | [código](https://github.com/xufangzhi/phi-Decoding) |  |
| [Salida temprana dinámica en modelos de razonamiento](https://arxiv.org/pdf/2504.15895) | arXiv 2025.4.22 | [código](https://github.com/iie-ycx/DEER) | Primero segmentar el pensamiento basándose en el token "Wait". Luego, generar "respuesta tentativa" y evaluar la confianza con los logits de "respuesta tentativa" para determinar si salir temprano. |

## Análisis de la compresión de CoT 

| Título | Publicación | Código | Método |
|----|----|----|----|
| [¿CoT o no CoT? La Cadena de Pensamiento ayuda principalmente en matemáticas y razonamiento simbólico](https://arxiv.org/pdf/2409.12183) | arXiv 2024.10.29 | [código](https://github.com/Zayne-sprague/To-CoT-or-not-to-CoT) | El CoT brinda un fuerte beneficio de rendimiento principalmente en tareas que involucran matemáticas o lógica, con ganancias mucho menores en otros tipos de tareas. |
| [¿Qué tan bien los LLM comprimen su propia Cadena de Pensamiento? Un enfoque basado en complejidad de tokens](https://arxiv.org/pdf/2503.01141) | arXiv 2025.3.3 | [código](https://github.com/Compressed-CoT/compressed-cot) | Encontrar la relación entre la longitud del CoT y la precisión, y existe una Cadena de Pensamiento intrínseca más corta para resolver satisfactoriamente cada tarea. |

## Razonamiento multimodal de CoT ![imagen](https://img.shields.io/badge/Multimodal-naranja)
| Título | Publicación | Código | Método |
|----|----|----|----|
| [Learn to Explain: Multimodal Reasoning via Thought Chains for Science Question Answering](https://arxiv.org/pdf/2209.09513) | NeurIPS 2022 | [código](https://scienceqa.github.io) | Un benchmark de Preguntas de Respuesta Científica (ScienceQA) que consiste en preguntas de opción múltiple multimodales con anotaciones de respuestas, lecciones y explicaciones. |
| [Interleaved-Modal Chain-of-Thought](https://arxiv.org/pdf/2411.19488) | arXiv 2025.3.17 | [código](https://github.com/jungao1106/ICoT) | Generar Cadena de Pensamiento multimodal entrelazada (ICoT) con información visual y textual emparejada. Considerar que la información visual inmediata generalmente es parte de la imagen de entrada en lugar de generar imagen adicional, y usar un método basado en atención para seleccionar algunos tokens visuales. |
| [Razonamiento eficiente con Pensamiento Oculto](https://arxiv.org/pdf/2501.19201) | arXiv 2025.1.31 | [código](https://github.com/shawnricecake/Heima) | Para LLM multimodales, diseñar un Encoder para condensar cada CoT intermedio en un solo token de pensamiento. También diseñar un Decoder para reconstruir procesos de razonamiento que se asemejen mucho a los CoTs originales. |
| [GoT: Liberando la capacidad de razonamiento de LLM multimodales para generación y edición visual](https://arxiv.org/pdf/2503.10639) | arXiv 2025.3.13 | [código](https://github.com/rongyaofang/GoT) | Transformar prompts de entrada en cadenas de razonamiento explícitas con coordenadas para razonamiento semántico-spacial. |
| [Visual Sketchpad: Bosquejo visual como Cadena de Pensamiento multimodal para LLM](https://arxiv.org/pdf/2406.09403) | NeurIPS 2024 | [código](https://visualsketchpad.github.io) | Para tareas matemáticas, usar paquetes Python como matplotlib y networkx para graficar; Para tareas de visión, aprovechar modelos especialistas de visión (por ejemplo, herramientas de detección, segmentación y marcado). |
| [Cadena de Pensamiento Visual: Conectar brechas lógicas mediante infillings multimodales](https://arxiv.org/pdf/2305.02317) | arXiv 2024.1.23 | [código](https://github.com/dannyrose30/VCOT) | Aprovechar prompting para unir recursivamente las brechas lógicas dentro de datos secuenciales. Usar guía visual para generar infillings multimodales sintéticos que agreguen información consistente y novedosa. |
| [Prompting de imagen de pensamiento para refinar razonamiento visual en LLM multimodales](https://arxiv.org/pdf/2405.13872) | arXiv 2024.5.29 | x | Primero, usar MLLM para diseñar pasos visuales y textuales (planificación), guiando al modelo para utilizar herramientas externas de procesamiento de imágenes para generar una razonabilidad multimodal (acción). |
| [Imagine while Reasoning in Space: Visualización multimodal de Pensamiento](https://arxiv.org/pdf/2501.07542) | arXiv 2025.1.13 | [código](https://thegenerality.com/agi/) | |


## Cadena de Modelos
| Título | Publicación | Código | Método |
|----|----|----|----|
| [Chain-of-Model Learning for Language Model](https://arxiv.org/pdf/2505.11820) | arXiv 2025.5.17 | [código](https://github.com/microsoft/CoLM) |  |
