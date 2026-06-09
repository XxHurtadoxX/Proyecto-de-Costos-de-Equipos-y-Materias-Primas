# Informe. Gestión de costos operativos en un proyecto de construcción

---

## Explicación del caso

Una empresa constructora enfrenta un problema recurrente en la fase de planeación financiera: los costos de adquisición de dos equipos críticos, denominados Equipo 1 y Equipo 2, oscilan con el mercado de materias primas y esa variabilidad dificulta la elaboración de presupuestos confiables. La gerencia sospecha que los precios de tres insumos comerciales, identificados como X, Y y Z, explican buena parte del comportamiento de esos costos, pero no cuenta con un modelo que cuantifique la relación ni con una proyección que ayude a anticipar el gasto en los meses por venir.

El objetivo del trabajo fue doble. Primero, identificar qué materias primas explican el costo de cada equipo y con qué peso, descartando las que resulten irrelevantes. Segundo, construir una proyección mensual con intervalos de incertidumbre que la gerencia pueda usar como referencia para negociaciones con proveedores y para el seguimiento presupuestal de cada fase de obra.

Los datos disponibles cubren el período del 4 de enero de 2010 al 31 de agosto de 2023, con 3.530 observaciones diarias de las cinco series alineadas. Los archivos crudos de cada materia prima llegaron en formatos heterogéneos: separadores distintos, fechas en formato europeo, columnas en orden invertido y un volumen considerable de faltantes en Y. La limpieza y la alineación temporal forman parte integral del análisis.

---

## Supuestos

El primer supuesto de trabajo es que los precios de los equipos son combinaciones lineales de las materias primas más un componente de ruido pequeño y estable. Esta hipótesis no se impone desde el inicio sino que se verifica empíricamente contra los datos; la coherencia entre los coeficientes recuperados y el error de reconstrucción da respaldo a esa premisa.

Para la imputación de faltantes se optó por relleno hacia adelante con un límite de siete días. En series de precios de mercado, el último precio conocido es el precio vigente cuando el mercado no opera, de modo que este método refleja la realidad operativa sin distorsionar la varianza de la serie. Se evitó deliberadamente la imputación por media global porque aplana la dinámica de la serie y destruye la señal que el modelo debe capturar.

La agregación de diario a mensual se hizo por promedio aritmético del mes. Para la planeación presupuestal de una fase de obra, el costo medio mensual es el indicador pertinente. El precio de cierre habría introducido ruido adicional sin mejorar la calidad del pronóstico.

El horizonte de proyección se fijó en tres meses. Los precios diarios de materias primas industriales son altamente volátiles y un horizonte diario largo produce intervalos tan amplios que pierden utilidad práctica. Tres meses coincide con la duración típica de una fase de obra y permite a la gerencia tomar decisiones de contratación o de cobertura con base en una ventana razonable de certidumbre. El horizonte máximo se evalúa hasta seis meses en la sección de mejoras.

---

## Formas para resolver el caso y la opción tomada en esta prueba

Hay dos enfoques naturales para este problema. El primero consiste en pronosticar directamente la serie de costos de cada equipo con un modelo univariado, sin pasar por las materias primas. El segundo construye una relación estructural entre los insumos y los equipos, pronostica los insumos y propaga esos pronósticos a través de la relación estimada. El primer enfoque es más simple pero opaco: no permite atribuir el cambio en el costo a ningún factor ni aprovechar la información disponible sobre el mercado de insumos. El segundo es más elaborado pero ofrece trazabilidad, interpretación económica y la posibilidad de incorporar señales de mercado externas. Se eligió el enfoque estructural.

Para estimar la relación se consideraron tres variantes. La regresión de mínimos cuadrados ordinarios en niveles es directa e interpretable, pero expone al riesgo de regresión espuria cuando las series son no estacionarias. Los mínimos cuadrados no negativos imponen que los coeficientes sean positivos, lo que tiene sentido económico si los equipos son mezclas de insumos, pero sacrifica flexibilidad. La regresión en cambios porcentuales elimina la tendencia y reduce el riesgo de espuriosidad, aunque con menor R² por el ruido diario. Se trabajó con OLS en niveles respaldado por la prueba de cointegración de Engle-Granger, que verifica formalmente que la relación no es espuria, más el análisis en cambios como confirmación adicional de la jerarquía de variables.

Para el pronóstico de cada materia prima se evaluó un abanico amplio de modelos bajo un mismo protocolo de backtesting temporal, dividido en dos familias. La primera son los modelos clásicos de series de tiempo. Se incluyó ARIMA con selección automática de órdenes por criterio AIC y el suavizamiento exponencial de la familia Holt-Winters. La segunda son los modelos de aprendizaje automático de árboles potenciados por gradiente, representados por LightGBM y XGBoost. Estos últimos no entienden el tiempo de forma nativa, así que se les construyó una ingeniería de características inspirada en el análisis técnico de mercados, con razones frente a medias móviles simples y exponenciales, momentum a varios horizontes, volatilidad reciente, índice de fuerza relativa y posición dentro de las bandas de Bollinger. Para que los árboles pudieran proyectar sobre series con tendencia se predijo el retorno logarítmico acumulado en lugar del nivel, y se entrenó un modelo directo por cada paso del horizonte de modo que ningún predictor usara información posterior al origen de la predicción. Como línea base se incluyó un promedio móvil de tres meses, que sirve solo para poner en perspectiva la ganancia de los modelos propuestos.

La experimentación dejó conclusiones claras. Transformar la serie con logaritmo mejoró el ARIMA, coherente con precios cuya varianza crece con el nivel. Ampliar la malla de órdenes y agregar términos estacionales empeoró el desempeño fuera de muestra, lo que confirma que la parsimonia es la decisión correcta con una historia mensual tan corta. Para asegurar que la comparación entre familias no dependiera de afinar mal los árboles, se llevó a cabo una búsqueda aleatoria de sesenta configuraciones de hiperparámetros para LightGBM y para XGBoost, en versión univariada y multivariada, por cada materia prima, evaluando cada candidata sobre decenas de orígenes móviles. Incluso con esa afinación los modelos de aprendizaje automático se quedaron en empate técnico con el ARIMA sobre logaritmo en el error puntual, sin superarlo en ninguna serie. El ARIMA sobre logaritmo quedó como referencia univariada, a la espera de la comparación multivariada y de las métricas probabilísticas que deciden la asignación final.

Quedaba por explorar si las materias primas se ayudan a predecir entre sí. La prueba de causalidad de Granger sobre las series mostró que X e Y se predicen mutuamente, que Y recibe además influencia de Z, y que Z es prácticamente exógena. Coherente con eso, se ajustó un modelo vectorial autorregresivo sobre las diferencias del logaritmo de las tres series, que las pronostica de forma conjunta, y se lo comparó con el ARIMA univariado bajo el backtesting de origen móvil. El VAR mejora a X de forma consistente: reduce su error puntual de alrededor de 12.3% a 11.7% y conserva una cobertura del intervalo cercana al noventa por ciento, una ventaja que se mantuvo al variar el número de orígenes entre cincuenta y seis y noventa y dos. La causalidad mutua lo explica, pues el precio de Y ayuda a anticipar el de X. Con solo cinco cortes esa ventaja quedaba enmascarada por el ruido del muestreo, y solo al promediar sobre decenas de orígenes se vuelve nítida; por eso la evaluación se hace sobre muchos orígenes.

Para Y y para Z apareció un matiz que el MAPE por sí solo no revela. En el error puntual el ARIMA sobre logaritmo igualaba o superaba al VAR, pero ese ARIMA es de la forma ARIMA(0,1,1): un paseo aleatorio cuyo pronóstico es plano, una línea horizontal que repite el último valor observado. Para planear un presupuesto, un pronóstico plano aporta poco, y un MAPE bajo no basta para justificarlo. Por eso la evaluación se amplió a métricas de pronóstico probabilístico, estándar en la literatura: el MASE, que escala el error contra el del paseo aleatorio y por construcción no premia a un modelo que se queda quieto; el CRPS, que evalúa toda la distribución predictiva; y el Winkler o Interval Score, que evalúa el intervalo penalizando tanto su amplitud como las veces que el valor real cae fuera. Se añadió además una restricción explícita de no planitud, porque el negocio necesita un pronóstico con dinámica aunque cueste algo de error. Bajo este criterio se compararon, sobre alrededor de trescientos veinte orígenes por serie, todos los candidatos con dinámica propia: el ARIMA con deriva, el suavizamiento de Holt con tendencia amortiguada, un autorregresivo en niveles con reversión a la media (la hipótesis económica clásica para materias primas) y el método Theta, frente al VAR multivariado. El VAR superó a todas las alternativas univariadas no planas en MASE, CRPS y Winkler, confirmando que las tres materias se describen mejor como un sistema que co-mueve; pero en Z seguía quedando casi plano, con un cambio inferior al uno por ciento sobre el horizonte.

Ese residuo de planitud en Z tenía una explicación de fondo. El VAR se ajusta sobre las diferencias del logaritmo y, cuando el criterio de información selecciona pocos rezagos, su pronóstico agota la dinámica en uno o dos pasos y converge a la deriva del sistema. La teoría de series cointegradas ofrece un modelo más apropiado. La prueba de la traza de Johansen sobre el sistema en logaritmo rechazó la ausencia de cointegración en todos los niveles, tanto en frecuencia mensual como diaria, lo que confirma que las tres materias comparten relaciones de equilibrio de largo plazo. En un sistema así, el modelo coherente no es un VAR en diferencias sino el de corrección de error vectorial, el VECM, que incorpora un término que atrae cada serie de vuelta al equilibrio cuando se desvía y que, por su propia naturaleza, introduce curvatura estructural en lugar de la recta del paseo aleatorio. Sobre Z, la serie más plana, el VECM mejoró todo a la vez: el error puntual, con un MASE que pasó de 2.05 a 1.80, una reducción del doce por ciento; el intervalo, en CRPS y en Winkler; y la planitud, que subió de 0.007 a 0.023. Para preservar la consistencia matemática del bloque, dado que las tres materias se proyectan en conjunto y su covarianza se propaga luego a los equipos por simulación, se adoptó el VECM unificado para el sistema completo en lugar de mezclar familias por serie. Los coeficientes de ajuste estimados resultaron además económicamente coherentes: Y tiene la velocidad de ajuste más baja, es decir, es débilmente exógena y actúa como el ancla que fija el equilibrio, mientras que X y Z son las que revierten hacia él, lo que concuerda con que Y es la variable estructural dominante identificada en la relación de costos.

El pronóstico se entrega en dos granularidades con necesidades distintas, atendidas por el mismo sistema VECM ajustado a cada frecuencia. El pronóstico mensual, que es el de planeación presupuestal a tres meses, admite cierta estabilidad: ahí el término de corrección de error opera de forma suave y entrega trayectorias con dinámica moderada. El pronóstico diario, pensado para leer el corto plazo en las gráficas interactivas, exige más movimiento: a frecuencia diaria las diferencias son casi ruido blanco y un VAR colapsaría en una recta, mientras que el VECM, anclado al equilibrio de largo plazo, multiplica la curvatura del pronóstico por un factor de siete a ocho. Una sola familia de modelos, con un parámetro de configuración por horizonte, cubre así ambas granularidades sin sacrificar coherencia. El ARIMA sobre logaritmo, el ETS, el VAR en diferencias y el LightGBM multivariado quedan disponibles en la fábrica de modelos como alternativas probadas.

Se construyó también el análogo multivariado en aprendizaje automático, tomando el mejor árbol univariado, LightGBM, y agregándole señales de las otras series. Este modelo es competitivo en el error puntual de X, lo que confirma de forma no lineal la relación que Granger detecta entre Y y X. Sin embargo, en su forma natural sus intervalos resultaron gravemente mal calibrados, con una cobertura cercana al 20% frente al 90% objetivo, porque los árboles memorizan el residuo dentro de muestra y producen bandas demasiado estrechas. Antes de descartarlo se le dio una oportunidad justa en la dimensión de la incertidumbre: se le añadieron intervalos calibrados por predicción conforme, que usa los residuos fuera de muestra de la cola del entrenamiento, y por pérdida cuantil, que predice directamente los cuantiles extremos. La calibración conforme funcionó y elevó la cobertura del veinte por ciento a un rango de setenta a ochenta y seis por ciento, un resultado metodológico valioso, pero todavía por debajo del ochenta y tres a noventa y uno por ciento que entregan los modelos clásicos con sus intervalos analíticos o de simulación. Sin ventaja en el punto tras la afinación de hiperparámetros y con intervalos aún inferiores a los del clásico, el aprendizaje automático quedó documentado como alternativa probada pero no se adoptó. La decisión de modelo se tomó entonces no solo por el error puntual sino también por la calidad de la cuantificación de la incertidumbre.

Para no dar por cerrada la búsqueda sin contrastarla con la literatura, se revisaron varios trabajos recientes sobre pronóstico de precios de materias primas y energía, y se implementaron dos de sus líneas más prometedoras para probarlas bajo el mismo protocolo. La primera es el análisis espectral singular, una técnica de descomposición que separa la señal del ruido y proyecta la señal reconstruida, aplicada con éxito a precios de granos en la literatura. La segunda es la modelación de la volatilidad condicional con un GARCH, que en lugar de un intervalo de ancho constante produce bandas que se ensanchan en épocas turbulentas. Ninguna de las dos superó al sistema clásico sobre estas series. El análisis espectral singular extrapola ciclos espurios en series tan cercanas a un paseo aleatorio y se degrada tanto en el punto como en la cobertura; el GARCH apenas modifica el intervalo, porque el agrupamiento de volatilidad es débil a escala mensual y este enfoque rinde sobre todo con datos diarios o de mayor frecuencia. El ejercicio se documenta de forma transparente: validar la literatura y no adoptarla a ciegas es parte del rigor del trabajo.

La arquitectura permite fijar la estrategia del sistema, y una estrategia distinta para el horizonte diario, desde la configuración, y cambiar cualquiera de estas decisiones con una sola línea gracias al patrón Strategy y a la fábrica de modelos. El ARIMA sobre logaritmo, el ETS, el VAR en diferencias y el LightGBM multivariado quedan disponibles como alternativas evaluadas. El detalle de todos estos experimentos está en los cuadernos de la carpeta de notebooks y en los scripts de la carpeta de experimentos.

La incertidumbre del pronóstico de los equipos se cuantificó por simulación Monte Carlo. Para cada paso del horizonte se generaron 10.000 trayectorias de cada materia prima, muestreadas a partir de la distribución implícita en su intervalo de pronóstico, y se aplicaron los pesos estructurales. El intervalo del equipo es el cuantil empírico de esas 10.000 realizaciones. Este procedimiento propaga correctamente la incertidumbre compuesta de los tres insumos a la vez. El sistema VECM entrega para cada materia un intervalo analítico derivado de la varianza del error de pronóstico del bloque cointegrado, que es la entrada de la simulación; así, todo el tratamiento de la incertidumbre, desde la materia prima hasta el costo del equipo, se mantiene coherente dentro de un mismo sistema multivariado.

---

## Resultados del análisis de los datos y los modelos

**Estacionariedad.** La prueba de Dickey-Fuller aumentada aplicada a cada serie en niveles rechaza la estacionariedad en todos los casos, con p-valores entre 0.108 y 0.428. Las cinco series son integradas de orden uno, lo que es esperable para series de precios de activos y materias primas industriales. Antes de modelar se diferencia una vez para trabajar con series estacionarias en los modelos ARIMA.

| Serie | Estadístico ADF | p-valor | ¿Estacionaria? |
|---|---|---|---|
| X | −1.705 | 0.428 | No |
| Y | −2.530 | 0.108 | No |
| Z | −2.203 | 0.205 | No |
| Equipo 1 | −2.390 | 0.145 | No |
| Equipo 2 | −1.906 | 0.329 | No |

**Multicolinealidad.** El factor de inflación de varianza entre los tres regresores es bajo. X tiene VIF de 1.34, Y de 3.61 y Z de 3.54. Ninguno supera el umbral crítico de 10, por lo que la estimación de los coeficientes no está contaminada por multicolinealidad y los p-valores son confiables.

**Relación estructural.** La regresión OLS de cada equipo sobre las tres materias primas produce los siguientes resultados en los 3.530 datos diarios.

*Equipo 1*

El modelo explica el 99.5% de la varianza del costo (R² = 0.9947). X tiene un coeficiente de 0.199 con p < 0.001 e Y un coeficiente de 0.800 con p < 0.001. Z resulta completamente irrelevante, con un coeficiente de 0.000 y p = 0.999. La fórmula que describe el Equipo 1 es, en la práctica, una combinación de X e Y en proporción aproximada de 20% y 80%.

*Equipo 2*

El modelo explica el 99.2% de la varianza (R² = 0.9915). Los tres insumos son significativos con p < 0.001 y sus coeficientes son casi idénticos: X = 0.333, Y = 0.336, Z = 0.332. El Equipo 2 equivale al promedio simple de los precios de las tres materias primas.

La exactitud de reconstrucción valida ambas fórmulas: el error porcentual medio de reconstrucción es 1.52% para el Equipo 1 y 1.49% para el Equipo 2, lo que confirma que la relación lineal captura prácticamente toda la señal presente en los datos.

| Variable | Coef. Equipo 1 | p-valor | Coef. Equipo 2 | p-valor |
|---|---|---|---|---|
| X | 0.199 | < 0.001 | 0.333 | < 0.001 |
| Y | 0.800 | < 0.001 | 0.336 | < 0.001 |
| Z | 0.000 | 0.999 | 0.332 | < 0.001 |
| R² | 0.9947 | | 0.9915 | |
| MAPE reconstrucción | 1.52% | | 1.49% | |

**Cointegración.** Dado que las series son I(1), la regresión en niveles podría ser espuria aunque el R² sea alto. La prueba de cointegración de Engle-Granger verifica si los residuos del OLS son estacionarios. Para el Equipo 1 el estadístico ADF sobre los residuos es −58.3 (p ≈ 0), y para el Equipo 2 es −36.9 (p ≈ 0). En ambos casos se rechaza con holgura la hipótesis de raíz unitaria en los residuos: la relación de largo plazo es genuina y no espuria.

**Diagnósticos del OLS e inferencia robusta.** Que las variables cointegren tiene una consecuencia favorable. Los coeficientes del OLS en niveles son súper-consistentes, de modo que los pesos estimados son válidos. El punto delicado son los errores estándar, que en una regresión cointegrante pueden estar sesgados por autocorrelación o heterocedasticidad de los residuos. Por eso se verificaron los supuestos. La prueba de Durbin-Watson dio 1.96 para el Equipo 1 y 2.04 para el Equipo 2, y la de Breusch-Godfrey no detectó autocorrelación (p de 0.84 y 0.06). Esto ocurre porque la relación es casi una identidad contable, así que el residuo es ruido pequeño y poco persistente. Sí se detectó heterocedasticidad y no normalidad de los residuos (Breusch-Pagan y Jarque-Bera con p prácticamente nulos), lo que invalida los errores estándar clásicos. Para corregirlo se reestimó la significancia con errores estándar robustos de Newey-West (HAC) y con mínimos cuadrados dinámicos (DOLS, Stock-Watson), que son los métodos correctos para una relación cointegrante. Bajo ambos, las conclusiones no cambian. La materia prima Z sigue siendo no significativa para el Equipo 1, con un p robusto de 0.999, y X e Y siguen siendo altamente significativas. Como contraste adicional se corrió una regresión en primeras diferencias, que ofrece inferencia limpia sin riesgo de espuriosidad. Confirma la misma jerarquía, con Y como motor dominante de ambos equipos. La selección de variables es por lo tanto robusta al método de inferencia.

---

## Proyección de costos y horizonte de predicción

Las tres materias se pronostican de forma conjunta con un sistema de corrección de error vectorial (VECM) sobre el logaritmo de los precios. Al modelarlas como un bloque cointegrado, el pronóstico de cada una incorpora la dinámica de las otras y, gracias al término de corrección de error que las atrae a su equilibrio de largo plazo, produce trayectorias con movimiento en lugar de una línea plana. El horizonte de proyección es septiembre, octubre y noviembre de 2023. Los intervalos corresponden a un nivel de confianza del 90% y provienen de la varianza analítica del error de pronóstico del VECM, reexpresada a la escala de precio; la incertidumbre compuesta de los tres insumos se propaga luego al costo de los equipos por simulación Monte Carlo.

**Pronóstico de materias primas**

| Mes | X media | X IC 90% | Y media | Y IC 90% | Z media | Z IC 90% |
|---|---|---|---|---|---|---|
| Sep 2023 | 86.11 | [75.39 – 98.35] | 556.59 | [511.19 – 606.03] | 2,119.32 | [1,979.77 – 2,268.71] |
| Oct 2023 | 85.82 | [69.04 – 106.69] | 554.53 | [479.08 – 641.85] | 2,101.11 | [1,895.19 – 2,329.40] |
| Nov 2023 | 85.14 | [63.85 – 113.53] | 550.81 | [453.19 – 669.47] | 2,082.06 | [1,833.83 – 2,363.89] |

X y Z ceden de forma gradual respecto a su nivel reciente —Z deja de ser la línea plana que entregaba el VAR y desciende mes a mes por efecto del término de corrección de error—, mientras que Y se proyecta casi estable cerca de su último valor, coherente con su papel de ancla débilmente exógena del sistema. Los intervalos se amplían con el horizonte y son asimétricos por la escala logarítmica, lo que refleja de manera más realista que un precio puede subir sin techo pero está acotado por abajo.

La figura siguiente muestra las proyecciones mensuales para cada materia prima. La línea de observados llega hasta agosto de 2023; a partir de septiembre se superponen la media del modelo con su banda de confianza del 90% (azul) y la proyección constante del SMA3 (naranja punteado). La línea vertical marca el límite entre historia y pronóstico.

![Proyecciones mensuales de materias primas](figures/fig_materias_mensual.png)

La vista diaria amplía el contexto: se muestran los últimos 18 meses de datos diarios y las proyecciones mensuales se superponen como segmentos horizontales dentro de cada mes pronosticado, lo que permite apreciar la variabilidad intradía del período histórico frente a la estimación puntual del modelo.

![Serie diaria de materias primas con proyección mensual](figures/fig_materias_diario.png)

**Pronóstico de costos de equipos**

Los pronósticos de los equipos se obtienen aplicando los pesos estructurales a las distribuciones simuladas de las materias primas por Monte Carlo. La variabilidad compuesta de los tres insumos determina la amplitud del intervalo.

| Mes | Equipo 1 media | Equipo 1 IC 90% | Equipo 2 media | Equipo 2 IC 90% |
|---|---|---|---|---|
| Sep 2023 | 462.96 | [423.60 – 503.04] | 920.14 | [867.86 – 973.23] |
| Oct 2023 | 459.89 | [390.32 – 529.34] | 913.00 | [829.32 – 994.78] |
| Nov 2023 | 456.82 | [361.76 – 551.42] | 907.32 | [805.13 – 1,009.79] |

Para el Equipo 1, cuyo costo depende casi exclusivamente de Y, la incertidumbre refleja principalmente la volatilidad de ese insumo. Para el Equipo 2, la incertidumbre es la suma de las contribuciones de los tres insumos en partes iguales, lo que produce intervalos más amplios en términos absolutos.

![Proyecciones mensuales de costos de equipos](figures/fig_equipos_mensual.png)

![Serie diaria de equipos con proyección mensual](figures/fig_equipos_diario.png)

**Comparación contra la línea base**

El backtesting es de origen móvil con ventana de entrenamiento expandible y se evalúa sobre alrededor de setenta orígenes consecutivos, cada uno de los cuales predice sin ver el futuro. Promediar sobre tantos orígenes da estimaciones de error mucho más estables que una validación de pocos cortes. La tabla resume, para el sistema VECM adoptado, no solo el MAPE sino el MASE, el CRPS y el Winkler, junto con la cobertura del intervalo del 90%. El MASE compara contra el paseo aleatorio: a un horizonte de tres meses un valor cercano a dos es lo esperable, y lo relevante es que el modelo mejora ese referente sin colapsar en una línea plana. Frente al SMA3 que usan las empresas sin analítica, el VECM reduce el MAPE en un 15% para X, 20% para Y y 28% para Z.

| Serie | Modelo | MAPE | MASE | CRPS | Winkler | Cobertura 90% | vs SMA3 |
|---|---|---|---|---|---|---|---|
| X | VECM | 12.1% | 1.72 | 5.4 | 45 | 87% | −15% |
| Y | VECM | 7.8% | 2.25 | 35.2 | 283 | 86% | −20% |
| Z | VECM | 5.8% | 1.94 | 99.4 | 876 | 81% | −28% |

Estos resultados reflejan las decisiones de modelado. La transformación logarítmica mejoró de forma consistente al ARIMA frente al modelo en niveles, pero el ARIMA sobre logaritmo es un paseo aleatorio cuyo pronóstico es plano; aunque su MAPE puntual sea competitivo en Y y Z, no entrega la dinámica que la planeación necesita. El sistema VECM, al pronosticar las tres materias como un bloque cointegrado, produce trayectorias con movimiento mediante su término de corrección de error y mejora con holgura al SMA3 en las tres series, con la mayor ganancia justamente en Z, la serie que el VAR dejaba casi plana. En MASE, CRPS y Winkler supera a todos los modelos univariados con dinámica —el ARIMA con deriva, el Holt amortiguado, el autorregresivo con reversión a la media y el Theta—, y los modelos de aprendizaje automático, evaluados con búsqueda de hiperparámetros e intervalos calibrados por predicción conforme, se acercaron pero no los superaron. El paso de X e Y de un VAR en diferencias al VECM cuesta apenas tres décimas de punto de MAPE, un precio menor a cambio de un sistema matemáticamente coherente y de un pronóstico con dinámica en las tres series. La interpretación práctica es que el sistema de tres materias se describe mejor de forma conjunta, y el modelo elegido comete errores sistemáticamente menores que el SMA3, lo que justifica su adopción para la planeación presupuestal.

**Validación fuera de muestra con datos reales posteriores al entrenamiento**

El backtesting de origen móvil ya simula el escenario real, pero los archivos crudos de las materias primas ofrecen una prueba todavía más exigente: contienen observaciones posteriores al rango con el que se entrenaron los modelos, que terminan en agosto de 2023. Esos datos nunca se usaron para ajustar ni para seleccionar el modelo, así que constituyen un conjunto de prueba genuinamente fuera de muestra. La cobertura de ese periodo posterior no es uniforme: la materia prima X dispone de siete meses completos, de septiembre de 2023 a marzo de 2024, suficientes para una validación sólida; Y solo alcanza dos semanas y Z no tiene datos posteriores, por lo que la validación cuantitativa se concentra en X, con honestidad sobre ese límite. Ajustando el sistema VECM con los datos de entrenamiento y proyectando siete meses hacia adelante, el pronóstico de X frente a los valores reales nunca vistos alcanza un MAPE fuera de muestra del 4.7% y una cobertura del intervalo del 90% del cien por ciento sobre los siete meses. El error fuera de muestra es incluso inferior al del backtesting, lo que se explica porque esta ventana específica fue un periodo más tranquilo que el modelo siguió con precisión; conviene leerlo con la cautela propia de una muestra de siete puntos, pero confirma que la calibración del intervalo y la trayectoria del pronóstico se sostienen sobre datos completamente nuevos.

![Validación fuera de muestra de la materia prima X](figures/fig_validacion_oos.png)

---

## El agente conversacional: de un sistema de IA a un agente

La solución se acompaña de una interfaz conversacional que permite consultar los resultados en lenguaje natural. Conviene precisar en qué se diferencia esta pieza de un sistema de inteligencia artificial convencional, porque no es un matiz de marketing sino una distinción de arquitectura.

Un sistema de IA convencional es, en esencia, una función que transforma una entrada en una salida. Un modelo de pronóstico que recibe la historia de un precio y devuelve la proyección del próximo trimestre es un ejemplo. Un modelo de lenguaje que recibe un texto y devuelve la continuación más probable es otro. En ambos casos el comportamiento es fijo y reactivo. El sistema responde una sola vez, no decide qué hacer, no consulta fuentes externas por iniciativa propia y no conserva el hilo de una conversación. Su utilidad es real, pero su alcance termina donde termina la función que lo define.

Un agente añade tres capacidades sobre ese núcleo. La primera es el uso de herramientas, es decir, la posibilidad de actuar sobre su entorno consultando datos, ejecutando un cálculo o buscando información en la web, en lugar de limitarse a generar texto. La segunda es la autonomía, entendida como la facultad de decidir por sí mismo qué herramienta necesita según la pregunta, y de encadenar varias cuando una sola no basta. La tercera es la memoria, que le permite mantener el contexto de la conversación y responder preguntas de seguimiento sin perder el hilo. Sobre esas tres capacidades opera un ciclo de razonamiento que percibe la pregunta, decide una acción, observa el resultado y, con esa evidencia, elabora la respuesta. La diferencia con el modelo de lenguaje a secas es la misma que hay entre alguien que recita lo que sabe y alguien que sabe dónde buscar lo que no tiene en la cabeza.

El agente de este proyecto materializa esa definición con tres herramientas. La primera consulta los resultados del modelo, los pesos estructurales, el pronóstico con sus intervalos y las métricas de validación, de modo que cada cifra que cita proviene de un artefacto y no de una invención. La segunda busca contexto de mercado en internet, lo que complementa la proyección cuantitativa con señales cualitativas sobre el comportamiento reciente de las materias primas. La tercera calcula el costo proyectado para un horizonte futuro y simula escenarios hipotéticos, por ejemplo el efecto de un alza repentina en el precio de un insumo, encadenando el pronóstico de las materias primas con la relación estructural de costo. Esta última herramienta consume el modelo desplegado en la nube, lo que conecta la conversación con la infraestructura de inferencia descrita en la sección de arquitectura.

El diseño cuida de forma deliberada que el agente no alucine. Cuando una respuesta depende de una cifra, el agente está obligado a obtenerla con la herramienta correspondiente antes de responder, y un control adicional detecta las respuestas evasivas y fuerza el uso de la herramienta en lugar de permitir que el modelo se excuse por falta de contexto. El valor práctico es directo. Un gerente o un evaluador puede preguntar en lenguaje natural cuánto costará un equipo en dos meses o qué ocurre si un insumo se encarece, y recibir una respuesta fundamentada en el modelo, con su intervalo de confianza y su fuente, sin necesidad de leer código ni de abrir un archivo de resultados.

---

## Futuros ajustes o mejoras

El modelo actual es lineal y estático: los pesos se estiman sobre la historia completa y no se actualizan conforme llegan nuevos precios. Una primera mejora natural es implementar una ventana deslizante de reentrenamiento mensual automático, de modo que la relación estructural se ajuste ante cambios graduales en la cadena de suministro. Si en algún momento el precio de Z pasa a influir en el Equipo 1, el modelo lo detectaría y actualizaría los pesos sin intervención manual.

El horizonte de tres meses es conservador. Un análisis de sensibilidad sobre horizontes de cuatro, cinco y seis meses mostraría hasta dónde se puede extender la proyección antes de que el intervalo de confianza se vuelva demasiado ancho para ser útil. Para algunos equipos con poca volatilidad, como el Equipo 2 que depende de tres insumos bien comportados, el horizonte útil podría llegar a seis meses.

La incorporación de variables externas podría mejorar el pronóstico de X, que es la serie con mayor error relativo. Índices de actividad industrial, tasas de cambio o cotizaciones de contratos a futuro son candidatos naturales si el área de compras tiene acceso a esas fuentes. Ese tipo de extensión se implementa añadiendo regresores exógenos al sistema VECM (un VECMX) sin cambiar la arquitectura del pipeline.

En cuanto a la calidad de los datos, el archivo de Y llegó con muchos faltantes concentrados en ciertos períodos. Contar con la fuente original de ese insumo y entender si los faltantes corresponden a días sin mercado o a errores de extracción permitiría afinar la imputación y reducir el error en ese tramo.

Finalmente, el agente conversacional que acompaña este entregable es una primera versión liviana. Una mejora de producto significativa sería conectarlo en tiempo real al pipeline de datos, de modo que las respuestas reflejen siempre el último pronóstico disponible sin necesidad de regenerar los artefactos manualmente.

---

## Apreciaciones y comentarios del caso

La característica más relevante de este conjunto de datos es la precisión con que las relaciones lineales reproducen los costos de los equipos. Un R² de 0.99 con un error de reconstrucción menor al 2% no es habitual en datos reales de mercado, y sugiere que los equipos fueron diseñados o adquiridos bajo contratos con fórmulas de ajuste explícitas vinculadas a los precios de las materias primas. En la práctica, ese tipo de cláusula es común en contratos de largo plazo de equipos industriales pesados.

Esa precisión tiene una implicación operativa directa: una vez que la empresa conoce el precio de las materias primas en un mes determinado, puede calcular el costo de adquisición de sus equipos con menos del 2% de error, sin necesidad de negociar ni de esperar cotizaciones formales. El modelo no sustituye la negociación, pero sí provee una referencia objetiva que fortalece la posición del comprador.

El caso también ilustra un principio que conviene tener presente en cualquier análisis de series de tiempo: la correlación alta no garantiza una relación causal ni una relación de largo plazo estable. La prueba de cointegración fue indispensable para descartar que la afinidad entre las series fuera un artefacto estadístico, y la magnitud de los estadísticos obtenidos, −58 para el Equipo 1 y −37 para el Equipo 2, da una confianza muy alta en la solidez de esa relación.
