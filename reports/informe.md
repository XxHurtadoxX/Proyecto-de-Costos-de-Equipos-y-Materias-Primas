# Informe. Gestión de costos operativos en un proyecto de construcción

---

## Explicación del caso

Una empresa constructora enfrenta un problema recurrente en la fase de planeación financiera: los costos de adquisición de dos equipos críticos, denominados Equipo 1 y Equipo 2, oscilan en el mercado y esa variabilidad dificulta la elaboración de presupuestos confiables. La gerencia sospecha que los precios de tres materias primas, identificadas como X, Y y Z, explican buena parte del comportamiento de esos costos, pero no cuenta con un modelo que cuantifique la relación ni con una proyección que ayude a anticipar el gasto en los meses por venir.

El objetivo del trabajo fue doble. Primero, identificar qué materias primas explican el costo de cada equipo y con qué peso, descartando las que resulten irrelevantes. Segundo, construir una proyección mensual con intervalos de incertidumbre que la gerencia pueda usar como referencia para negociaciones con proveedores y para el seguimiento presupuestal de cada fase de obra.

Los datos disponibles cubren el período del 4 de enero de 2010 al 31 de agosto de 2023, con 3.530 observaciones diarias de las cinco series alineadas. Los archivos crudos de cada materia prima llegaron en formatos heterogéneos, con separadores distintos, fechas en formato europeo, columnas en orden invertido y un volumen considerable de faltantes en Y. La limpieza y la alineación temporal forman parte integral del análisis.

---

## Supuestos

El primer supuesto de trabajo es que los precios de los equipos son combinaciones lineales de las materias primas más un componente de ruido pequeño y estable. Esta hipótesis no se impone desde el inicio sino que se verifica empíricamente contra los datos; la coherencia entre los coeficientes recuperados y el error de reconstrucción da respaldo a esa premisa.

Para la imputación de faltantes se optó por relleno hacia adelante con un límite de siete días. En series de precios de mercado, el último precio conocido es el precio vigente cuando el mercado no opera, de modo que este método refleja la realidad operativa sin distorsionar la varianza de la serie. Se evitó deliberadamente la imputación por media global porque aplana la dinámica de la serie y destruye la señal que el modelo debe capturar.

La agregación de diario a mensual se hizo por promedio aritmético del mes. Para la planeación presupuestal de una fase de obra, el costo medio mensual es el indicador pertinente. El precio de cierre habría introducido ruido adicional sin mejorar la calidad del pronóstico.

El horizonte de proyección se fijó en tres meses. Los precios diarios de materias primas industriales son altamente volátiles y un horizonte diario largo produce intervalos tan amplios que pierden utilidad práctica. Tres meses coincide con la duración típica de una fase de obra y permite a la gerencia tomar decisiones de contratación o de cobertura con base en una ventana razonable de certidumbre. El horizonte máximo se evalúa hasta seis meses en la sección de mejoras.

---

## Formas para resolver el caso y la opción tomada

Hay dos enfoques naturales para este problema. El primero consiste en pronosticar directamente la serie de costos de cada equipo con un modelo univariado, sin pasar por las materias primas. El segundo construye una relación estructural entre los insumos y los equipos, pronostica los insumos y propaga esos pronósticos a través de la relación estimada. El primer enfoque es más simple pero opaco: no permite atribuir el cambio en el costo a ningún factor ni aprovechar la información disponible sobre el mercado de insumos. El segundo es más elaborado pero ofrece trazabilidad, interpretación económica y la posibilidad de incorporar señales de mercado externas. Se eligió el enfoque estructural.

Para estimar la relación se consideraron tres variantes. La regresión de mínimos cuadrados ordinarios en niveles es directa e interpretable, pero expone al riesgo de regresión espuria cuando las series no son estacionarias, es decir, cuando su media y varianza cambian a lo largo del tiempo en lugar de mantenerse constantes. Los mínimos cuadrados no negativos imponen que los coeficientes sean positivos, lo que tiene sentido económico si los equipos son mezclas de insumos, pero sacrifica flexibilidad. La regresión en cambios porcentuales elimina la tendencia y reduce el riesgo de espuriosidad, aunque con menor capacidad explicativa por el ruido diario. Se trabajó con mínimos cuadrados ordinarios en niveles, respaldados por la prueba de cointegración de Engle-Granger, que verifica formalmente que la relación no es espuria, más el análisis en cambios como confirmación adicional de la jerarquía de variables.

Para el pronóstico de cada materia prima se evaluó un abanico amplio de modelos bajo un mismo protocolo de backtesting temporal, dividido en dos familias. La primera son los modelos clásicos de series de tiempo. Se incluyó ARIMA, un modelo que captura la estructura interna de cada serie a partir de sus valores pasados y sus errores históricos, con selección automática de órdenes por criterio de información, y el suavizamiento exponencial de la familia Holt-Winters, que pondera los datos recientes más que los antiguos para adaptarse a cambios de nivel y tendencia. La segunda familia son los modelos de aprendizaje automático de árboles potenciados por gradiente, representados por LightGBM y XGBoost, que aprenden patrones complejos a partir de múltiples variables de entrada construidas a partir de la historia de cada serie. Como línea base se incluyó un promedio móvil de tres meses, que sirve únicamente para poner en perspectiva la ganancia de los modelos propuestos.

La experimentación dejó conclusiones claras. Transformar la serie con logaritmo mejoró el ARIMA, lo que es coherente con precios cuya varianza crece con el nivel. Ampliar la malla de órdenes y agregar términos estacionales empeoró el desempeño fuera de muestra, lo que confirma que la parsimonia es la decisión correcta con una historia mensual tan corta. Para asegurar que la comparación entre familias no dependiera de afinar mal los árboles, se llevó a cabo una búsqueda aleatoria de sesenta configuraciones de hiperparámetros para LightGBM y para XGBoost, evaluando cada candidata sobre decenas de orígenes móviles. Incluso con esa afinación, los modelos de aprendizaje automático se quedaron en empate técnico con el ARIMA sobre logaritmo en el error puntual, sin superarlo en ninguna serie. El ARIMA sobre logaritmo quedó como referencia univariada, a la espera de la comparación multivariada y de las métricas probabilísticas que deciden la asignación final.

Quedaba por explorar si las materias primas se ayudan a predecir entre sí. La prueba de causalidad de Granger, que evalúa si los valores pasados de una serie mejoran la predicción de otra, mostró que X e Y se predicen mutuamente, que Y recibe además influencia de Z, y que Z es prácticamente exógena, es decir, que su comportamiento no depende de las otras dos. Coherente con eso, se ajustó un modelo vectorial autorregresivo sobre las diferencias del logaritmo de las tres series, que las pronostica de forma conjunta, y se lo comparó con el ARIMA univariado bajo el backtesting de origen móvil. El modelo vectorial mejora a X de forma consistente: reduce su error puntual de alrededor de 12,3% a 11,7% y conserva una cobertura del intervalo cercana al noventa por ciento. La causalidad mutua lo explica, pues el precio de Y ayuda a anticipar el de X.

Para Y y para Z apareció un matiz que el error puntual por sí solo no revela. En esa dimensión, el ARIMA sobre logaritmo igualaba o superaba al modelo vectorial, pero ese ARIMA es de la forma con una sola diferencia y un solo rezago del error, lo que produce un pronóstico plano, una línea horizontal que repite el último valor observado. Para planear un presupuesto, un pronóstico plano aporta poco. Por eso la evaluación se amplió a métricas de pronóstico probabilístico. El error absoluto medio escalado, o MASE, compara el error del modelo contra el del paseo aleatorio, es decir, contra predecir siempre el último valor conocido; por construcción, no premia a un modelo que se queda quieto. El CRPS, o puntuación de reglas de probabilidad continua, evalúa toda la distribución predictiva en lugar de solo el valor central, penalizando tanto la inexactitud del pronóstico como el exceso de confianza. El puntaje de Winkler, también llamado Interval Score, evalúa la calidad del intervalo de confianza penalizando tanto su amplitud como las veces que el valor real cae fuera de él. Se añadió además una restricción explícita de no planitud, porque el negocio necesita un pronóstico con dinámica aunque cueste algo de error puntual. Bajo este criterio se compararon, sobre alrededor de trescientos veinte orígenes por serie, todos los candidatos con dinámica propia: el ARIMA con deriva, el suavizamiento de Holt con tendencia amortiguada, un autorregresivo con reversión a la media y el método Theta, frente al modelo vectorial autorregresivo. Este último superó a todas las alternativas univariadas no planas en MASE, CRPS y Winkler, confirmando que las tres materias se describen mejor como un sistema que co-evoluciona.

Ese resultado tenía una explicación de fondo que motivó un refinamiento adicional. El modelo vectorial en diferencias, cuando el criterio de información selecciona pocos rezagos, agota la dinámica en uno o dos pasos y converge a una recta, especialmente en Z. La teoría de series cointegradas ofrece un modelo más apropiado para ese caso. La cointegración ocurre cuando dos o más series no estacionarias comparten una relación de equilibrio de largo plazo que las mantiene unidas aunque cada una fluctúe en el corto plazo. La prueba de la traza de Johansen sobre el sistema en logaritmo rechazó la ausencia de cointegración en todos los niveles, confirmando que las tres materias comparten ese tipo de relación. En un sistema así, el modelo coherente no es un vectorial en diferencias sino el modelo de corrección de error vectorial, conocido como VECM. Este incorpora un término que atrae cada serie de vuelta al equilibrio cuando se desvía y, por su propia naturaleza, introduce curvatura estructural en el pronóstico en lugar de la recta del paseo aleatorio. Sobre Z, la serie más plana, el VECM mejoró simultáneamente el error puntual, con un MASE que pasó de 2,05 a 1,80, los intervalos según CRPS y Winkler, y la planitud del pronóstico. Para preservar la consistencia matemática del bloque, dado que las tres materias se proyectan en conjunto y su covarianza se propaga luego a los equipos por simulación, se adoptó el VECM unificado para el sistema completo. Los coeficientes de ajuste estimados resultaron además económicamente coherentes: Y tiene la velocidad de ajuste más baja, es decir, actúa como el ancla que fija el equilibrio, mientras que X y Z son las que revierten hacia él, lo que concuerda con que Y es la variable estructural dominante identificada en la relación de costos.

El pronóstico se entrega en dos granularidades con necesidades distintas. El pronóstico mensual, que es el de planeación presupuestal a tres meses, admite cierta estabilidad: el término de corrección de error opera de forma suave y entrega trayectorias con dinámica moderada. El pronóstico diario, pensado para leer el corto plazo en las gráficas interactivas, exige más movimiento: a frecuencia diaria las diferencias son casi ruido blanco y un modelo vectorial simple colapsaría en una recta, mientras que el VECM, anclado al equilibrio de largo plazo, multiplica la curvatura del pronóstico. Una sola familia de modelos, con un parámetro de configuración por horizonte, cubre así ambas granularidades sin sacrificar coherencia.

Se construyó también el análogo multivariado en aprendizaje automático, tomando el mejor árbol univariado, LightGBM, y agregándole señales de las otras series. Este modelo es competitivo en el error puntual de X, confirmando de forma no lineal la relación que la prueba de Granger detecta. Sin embargo, en su forma natural sus intervalos resultaron gravemente mal calibrados, con una cobertura cercana al 20% frente al 90% objetivo, porque los árboles memorizan el residuo dentro de muestra y producen bandas demasiado estrechas. Se le añadieron intervalos calibrados por predicción conforme, una técnica que usa los residuos fuera de muestra de la cola del entrenamiento para estimar márgenes más realistas, y por pérdida cuantil, que predice directamente los cuantiles extremos. La calibración conforme funcionó y elevó la cobertura del 20% a un rango de 70% a 86%, un resultado metodológico valioso, pero todavía por debajo del 83% a 91% que entregan los modelos clásicos con sus intervalos analíticos o de simulación. Sin ventaja en el punto tras la afinación de hiperparámetros y con intervalos aún inferiores a los del modelo clásico, el aprendizaje automático quedó documentado como alternativa probada pero no se adoptó.

Para no dar por cerrada la búsqueda sin contrastarla con la literatura, se revisaron varios trabajos recientes sobre pronóstico de precios de materias primas y energía, y se implementaron dos de sus líneas más prometedoras. La primera es el análisis espectral singular, una técnica de descomposición que separa la señal del ruido y proyecta la señal reconstruida. La segunda es la modelación de la volatilidad condicional con un modelo GARCH, que en lugar de un intervalo de ancho constante produce bandas que se ensanchan en épocas turbulentas. Ninguna de las dos superó al sistema clásico sobre estas series. El análisis espectral singular extrapola ciclos espurios en series tan cercanas a un paseo aleatorio; el GARCH apenas modifica el intervalo, porque el agrupamiento de volatilidad es débil a escala mensual y este enfoque rinde sobre todo con datos de alta frecuencia. El ejercicio se documenta de forma transparente: validar la literatura y no adoptarla a ciegas es parte del rigor del trabajo.

La incertidumbre del pronóstico de los equipos se cuantificó por simulación Monte Carlo. Para cada paso del horizonte se generaron 10.000 trayectorias de cada materia prima, muestreadas a partir de la distribución implícita en su intervalo de pronóstico, y se aplicaron los pesos estructurales. El intervalo del equipo es el cuantil empírico de esas 10.000 realizaciones. Este procedimiento propaga correctamente la incertidumbre compuesta de los tres insumos a la vez, de modo que todo el tratamiento de la incertidumbre, desde la materia prima hasta el costo del equipo, se mantiene coherente dentro de un mismo sistema multivariado.

---

## Resultados del análisis de los datos y los modelos

**Estacionariedad.** La prueba de Dickey-Fuller aumentada aplicada a cada serie en niveles rechaza la estacionariedad en todos los casos, con p-valores entre 0,108 y 0,428. Una serie estacionaria es aquella cuya media, varianza y estructura de autocorrelación permanecen constantes en el tiempo; cuando esto no se cumple, como ocurre aquí, se dice que la serie es integrada y debe diferenciarse antes de modelarla. Las cinco series son integradas de orden uno, lo que es esperable para series de precios de activos y materias primas industriales.

| Serie | Estadístico ADF | p-valor | ¿Estacionaria? |
|---|---|---|---|
| X | −1,705 | 0,428 | No |
| Y | −2,530 | 0,108 | No |
| Z | −2,203 | 0,205 | No |
| Equipo 1 | −2,390 | 0,145 | No |
| Equipo 2 | −1,906 | 0,329 | No |

**Multicolinealidad.** El factor de inflación de varianza, conocido como VIF, mide en qué medida la estimación de un coeficiente se ve afectada porque los regresores están correlacionados entre sí; valores superiores a 10 indican un problema grave. Entre los tres regresores de este modelo el VIF es bajo: X obtiene 1,34, Y 3,61 y Z 3,54. Ninguno supera el umbral crítico, por lo que la estimación de los coeficientes no está contaminada por multicolinealidad y los p-valores son confiables.

**Relación estructural.** La regresión de mínimos cuadrados ordinarios de cada equipo sobre las tres materias primas produce los siguientes resultados en los 3.530 datos diarios.

*Equipo 1*

El modelo explica el 99,5% de la varianza del costo (R² = 0,9947). X tiene un coeficiente de 0,199 con p < 0,001 e Y un coeficiente de 0,800 con p < 0,001. Z resulta completamente irrelevante, con un coeficiente de 0,000 y p = 0,999. La fórmula que describe el Equipo 1 es, en la práctica, una combinación de X e Y en proporción aproximada de 20% y 80%.

*Equipo 2*

El modelo explica el 99,2% de la varianza (R² = 0,9915). Los tres insumos son significativos con p < 0,001 y sus coeficientes son casi idénticos: X = 0,333, Y = 0,336, Z = 0,332. El Equipo 2 equivale al promedio simple de los precios de las tres materias primas.

La exactitud de reconstrucción valida ambas fórmulas. El error porcentual medio absoluto de reconstrucción, que mide qué tan lejos está el valor estimado del valor real en promedio expresado como porcentaje, es 1,52% para el Equipo 1 y 1,49% para el Equipo 2, lo que confirma que la relación lineal captura prácticamente toda la señal presente en los datos.

| Variable | Coef. Equipo 1 | p-valor | Coef. Equipo 2 | p-valor |
|---|---|---|---|---|
| X | 0,199 | < 0,001 | 0,333 | < 0,001 |
| Y | 0,800 | < 0,001 | 0,336 | < 0,001 |
| Z | 0,000 | 0,999 | 0,332 | < 0,001 |
| R² | 0,9947 | | 0,9915 | |
| Error de reconstrucción | 1,52% | | 1,49% | |

**Cointegración.** Dado que las series son integradas de orden uno, la regresión en niveles podría ser espuria aunque el R² sea alto. Una regresión espuria ocurre cuando dos series no estacionarias muestran alta correlación simplemente por compartir tendencia, sin que exista una relación económica real entre ellas. La prueba de cointegración de Engle-Granger descarta ese escenario verificando si los residuos del modelo son estacionarios. Para el Equipo 1 el estadístico sobre los residuos es −58,3 (p ≈ 0), y para el Equipo 2 es −36,9 (p ≈ 0). En ambos casos se rechaza con holgura la hipótesis de raíz unitaria en los residuos: la relación de largo plazo es genuina.

**Diagnósticos e inferencia robusta.** Los coeficientes del modelo de mínimos cuadrados en niveles son válidos gracias a la cointegración confirmada. El punto delicado son los errores estándar, que en una regresión cointegrante pueden estar sesgados por autocorrelación o heterocedasticidad de los residuos. La prueba de Durbin-Watson, que detecta autocorrelación de primer orden en los residuos, dio 1,96 para el Equipo 1 y 2,04 para el Equipo 2, ambos cercanos al valor ideal de 2, y la prueba de Breusch-Godfrey no detectó autocorrelación (p de 0,84 y 0,06). Sí se detectó heterocedasticidad, es decir, varianza no constante de los residuos, y no normalidad, lo que invalida los errores estándar clásicos. Para corregirlo se reestimó la significancia con errores estándar robustos de Newey-West y con mínimos cuadrados dinámicos, que son los métodos estadísticamente correctos para una relación cointegrante. Bajo ambos, las conclusiones no cambian: Z sigue siendo no significativa para el Equipo 1 y X e Y siguen siendo altamente significativas. Una regresión adicional en primeras diferencias confirma la misma jerarquía, con Y como motor dominante de ambos equipos.

---

## Proyección de costos y horizonte de predicción

Las tres materias se pronostican de forma conjunta con el sistema de corrección de error vectorial sobre el logaritmo de los precios. Al modelarlas como un bloque cointegrado, el pronóstico de cada una incorpora la dinámica de las otras y, gracias al término de corrección de error, produce trayectorias con movimiento en lugar de una línea plana. El horizonte de proyección cubre septiembre, octubre y noviembre de 2023. Los intervalos corresponden a un nivel de confianza del 90% y provienen de la varianza analítica del error de pronóstico del modelo; la incertidumbre compuesta de los tres insumos se propaga luego al costo de los equipos por simulación Monte Carlo.

**Pronóstico de materias primas**

| Mes | X media | X IC 90% | Y media | Y IC 90% | Z media | Z IC 90% |
|---|---|---|---|---|---|---|
| Sep 2023 | 86,11 | [75,39 – 98,35] | 556,59 | [511,19 – 606,03] | 2.119,32 | [1.979,77 – 2.268,71] |
| Oct 2023 | 85,82 | [69,04 – 106,69] | 554,53 | [479,08 – 641,85] | 2.101,11 | [1.895,19 – 2.329,40] |
| Nov 2023 | 85,14 | [63,85 – 113,53] | 550,81 | [453,19 – 669,47] | 2.082,06 | [1.833,83 – 2.363,89] |

X y Z ceden de forma gradual respecto a su nivel reciente. Z, que el modelo vectorial simple dejaba casi plana, desciende mes a mes por efecto del término de corrección de error. Y se proyecta casi estable cerca de su último valor, coherente con su papel de ancla débilmente exógena del sistema. Los intervalos se amplían con el horizonte y son asimétricos por la escala logarítmica, lo que refleja de manera más realista que un precio puede subir sin techo pero está acotado por abajo.

La figura siguiente muestra las proyecciones mensuales para cada materia prima. La línea de observados llega hasta agosto de 2023; a partir de septiembre se superponen la media del modelo con su banda de confianza del 90% y la proyección constante del promedio móvil de referencia. La línea vertical marca el límite entre historia y pronóstico.

![Proyecciones mensuales de materias primas](figures/fig_materias_mensual.png)

La vista diaria amplía el contexto: se muestran los últimos 18 meses de datos diarios y las proyecciones mensuales se superponen como segmentos horizontales dentro de cada mes pronosticado, lo que permite apreciar la variabilidad intradía del período histórico frente a la estimación puntual del modelo.

![Serie diaria de materias primas con proyección mensual](figures/fig_materias_diario.png)

**Pronóstico de costos de equipos**

Los pronósticos de los equipos se obtienen aplicando los pesos estructurales a las distribuciones simuladas de las materias primas por Monte Carlo. La variabilidad compuesta de los tres insumos determina la amplitud del intervalo.

| Mes | Equipo 1 media | Equipo 1 IC 90% | Equipo 2 media | Equipo 2 IC 90% |
|---|---|---|---|---|
| Sep 2023 | 462,96 | [423,60 – 503,04] | 920,14 | [867,86 – 973,23] |
| Oct 2023 | 459,89 | [390,32 – 529,34] | 913,00 | [829,32 – 994,78] |
| Nov 2023 | 456,82 | [361,76 – 551,42] | 907,32 | [805,13 – 1.009,79] |

Para el Equipo 1, cuyo costo depende casi exclusivamente de Y, la incertidumbre refleja principalmente la volatilidad de ese insumo. Para el Equipo 2, la incertidumbre es la suma de las contribuciones de los tres insumos en partes iguales, lo que produce intervalos más amplios en términos absolutos.

![Proyecciones mensuales de costos de equipos](figures/fig_equipos_mensual.png)

![Serie diaria de equipos con proyección mensual](figures/fig_equipos_diario.png)

**Comparación contra la línea base**

El backtesting, o evaluación retrospectiva del modelo, sigue un protocolo de origen móvil con ventana de entrenamiento expandible sobre alrededor de setenta orígenes consecutivos, cada uno de los cuales predice sin ver el futuro. Promediar sobre tantos orígenes da estimaciones de error mucho más estables que una validación de pocos cortes. La tabla resume, para el sistema adoptado, el MAPE, el MASE, el CRPS y el Winkler, junto con la cobertura del intervalo del 90%. El MASE compara contra el paseo aleatorio: a un horizonte de tres meses un valor cercano a dos es lo esperable para series de este tipo, y lo relevante es que el modelo mejora ese referente sin colapsar en una línea plana. Frente al promedio móvil de tres meses que usan las empresas sin analítica, el VECM reduce el error porcentual medio absoluto en un 15% para X, 20% para Y y 28% para Z.

| Serie | Modelo | MAPE | MASE | CRPS | Winkler | Cobertura 90% | vs. referencia |
|---|---|---|---|---|---|---|---|
| X | VECM | 12,1% | 1,72 | 5,4 | 45 | 87% | −15% |
| Y | VECM | 7,8% | 2,25 | 35,2 | 283 | 86% | −20% |
| Z | VECM | 5,8% | 1,94 | 99,4 | 876 | 81% | −28% |

Estos resultados reflejan las decisiones de modelado. La transformación logarítmica mejoró de forma consistente al ARIMA frente al modelo en niveles, pero ese ARIMA produce un pronóstico plano que no entrega la dinámica que la planeación necesita. El sistema VECM, al pronosticar las tres materias como un bloque cointegrado, genera trayectorias con movimiento y mejora con holgura al promedio móvil en las tres series, con la mayor ganancia justamente en Z. En MASE, CRPS y Winkler supera a todos los modelos univariados con dinámica, y los modelos de aprendizaje automático, evaluados con búsqueda de hiperparámetros e intervalos calibrados por predicción conforme, se acercaron pero no los superaron. La interpretación práctica es que el sistema de tres materias se describe mejor de forma conjunta, y el modelo elegido comete errores sistemáticamente menores que la referencia simple, lo que justifica su adopción para la planeación presupuestal.

**Validación fuera de muestra con datos reales posteriores al entrenamiento**

El backtesting de origen móvil ya simula el escenario real, pero los archivos crudos de las materias primas ofrecen una prueba todavía más exigente: contienen observaciones posteriores al rango con el que se entrenaron los modelos, que terminan en agosto de 2023. Esos datos nunca se usaron para ajustar ni para seleccionar el modelo, así que constituyen un conjunto de prueba genuinamente fuera de muestra. La cobertura de ese periodo posterior no es uniforme: la materia prima X dispone de siete meses completos, de septiembre de 2023 a marzo de 2024, suficientes para una validación sólida; Y solo alcanza dos semanas y Z no tiene datos posteriores, por lo que la validación cuantitativa se concentra en X. Ajustando el sistema con los datos de entrenamiento y proyectando siete meses hacia adelante, el pronóstico de X frente a los valores reales nunca vistos alcanza un error porcentual medio absoluto fuera de muestra del 4,7% y una cobertura del intervalo del 90% del cien por ciento sobre los siete meses. El error fuera de muestra es incluso inferior al del backtesting, lo que se explica porque esta ventana específica fue un periodo más tranquilo que el modelo siguió con precisión; conviene leerlo con la cautela propia de una muestra de siete puntos, pero confirma que la calibración del intervalo y la trayectoria del pronóstico se sostienen sobre datos completamente nuevos.

![Validación fuera de muestra de la materia prima X](figures/fig_validacion_oos.png)

---

## El agente conversacional

La solución se acompaña de una interfaz conversacional que permite consultar los resultados en lenguaje natural. Conviene precisar en qué se diferencia esta pieza de un sistema de inteligencia artificial convencional, porque no es un matiz de marketing sino una distinción de arquitectura.

Un sistema de inteligencia artificial convencional es, en esencia, una función que transforma una entrada en una salida. Un modelo de pronóstico que recibe la historia de un precio y devuelve la proyección del próximo trimestre es un ejemplo; un modelo de lenguaje que recibe un texto y devuelve la continuación más probable es otro. En ambos casos el comportamiento es fijo y reactivo: el sistema responde una sola vez, no decide qué hacer, no consulta fuentes externas por iniciativa propia y no conserva el hilo de una conversación.

Un agente añade tres capacidades sobre ese núcleo. La primera es el uso de herramientas, es decir, la posibilidad de actuar sobre su entorno consultando datos, ejecutando un cálculo o buscando información en la web, en lugar de limitarse a generar texto. La segunda es la autonomía, entendida como la facultad de decidir qué herramienta necesita según la pregunta y de encadenar varias cuando una sola no basta. La tercera es la memoria, que le permite mantener el contexto de la conversación y responder preguntas de seguimiento sin perder el hilo. Sobre esas tres capacidades opera un ciclo de razonamiento que percibe la pregunta, decide una acción, observa el resultado y, con esa evidencia, elabora la respuesta.

El agente de este proyecto materializa esa definición con tres herramientas. La primera consulta los resultados del modelo, los pesos estructurales, el pronóstico con sus intervalos y las métricas de validación, de modo que cada cifra que cita proviene de un artefacto y no de una invención. La segunda busca contexto de mercado en internet, complementando la proyección cuantitativa con señales cualitativas sobre el comportamiento reciente de las materias primas. La tercera calcula el costo proyectado para un horizonte futuro y simula escenarios hipotéticos, por ejemplo el efecto de un alza repentina en el precio de un insumo, encadenando el pronóstico de las materias primas con la relación estructural de costo.

El diseño cuida de forma deliberada que el agente no alucine. Cuando una respuesta depende de una cifra, el agente está obligado a obtenerla con la herramienta correspondiente antes de responder, y un control adicional detecta las respuestas evasivas y fuerza el uso de la herramienta. El valor práctico es directo: un gerente puede preguntar en lenguaje natural cuánto costará un equipo en dos meses o qué ocurre si un insumo se encarece, y recibir una respuesta fundamentada en el modelo, con su intervalo de confianza y su fuente, sin necesidad de leer código ni de abrir un archivo de resultados.

---

## Futuros ajustes o mejoras

El modelo actual es lineal y estático: los pesos se estiman sobre la historia completa y no se actualizan conforme llegan nuevos precios. Una primera mejora natural es implementar una ventana deslizante de reentrenamiento mensual automático, de modo que la relación estructural se ajuste ante cambios graduales en la cadena de suministro. Si en algún momento el precio de Z pasa a influir en el Equipo 1, el modelo lo detectaría y actualizaría los pesos sin intervención manual.

El horizonte de tres meses es conservador. Un análisis de sensibilidad sobre horizontes de cuatro, cinco y seis meses mostraría hasta dónde se puede extender la proyección antes de que el intervalo de confianza se vuelva demasiado ancho para ser útil. Para algunos equipos con poca volatilidad, como el Equipo 2 que depende de tres insumos bien comportados, el horizonte útil podría llegar a seis meses.

La incorporación de variables externas podría mejorar el pronóstico de X, que es la serie con mayor error relativo. Índices de actividad industrial, tasas de cambio o cotizaciones de contratos a futuro son candidatos naturales si el área de compras tiene acceso a esas fuentes. Ese tipo de extensión se implementa añadiendo regresores exógenos al sistema VECM sin cambiar la arquitectura del proceso.

En cuanto a la calidad de los datos, el archivo de Y llegó con muchos faltantes concentrados en ciertos períodos. Contar con la fuente original de ese insumo y entender si los faltantes corresponden a días sin mercado o a errores de extracción permitiría afinar la imputación y reducir el error en ese tramo.

El agente conversacional que acompaña este entregable es una primera versión liviana. Una mejora de producto significativa sería conectarlo en tiempo real al pipeline de datos, de modo que las respuestas reflejen siempre el último pronóstico disponible sin necesidad de regenerar los artefactos manualmente.

---

## Apreciaciones y comentarios del caso

La característica más relevante de este conjunto de datos es la precisión con que las relaciones lineales reproducen los costos de los equipos. Un coeficiente de determinación de 0,99 con un error de reconstrucción menor al 2% no es habitual en datos reales de mercado, y sugiere que los equipos fueron diseñados o adquiridos bajo contratos con fórmulas de ajuste explícitas vinculadas a los precios de las materias primas. En la práctica, ese tipo de cláusula es común en contratos de largo plazo de equipos industriales pesados.

Esa precisión tiene una implicación operativa directa: una vez que la empresa conoce el precio de las materias primas en un mes determinado, puede calcular el costo de adquisición de sus equipos con menos del 2% de error, sin necesidad de negociar ni de esperar cotizaciones formales. El modelo no sustituye la negociación, pero provee una referencia objetiva que fortalece la posición del comprador.

El caso también ilustra un principio que conviene tener presente en cualquier análisis de series de tiempo: la correlación alta no garantiza una relación causal ni una relación de largo plazo estable. La prueba de cointegración fue indispensable para descartar que la afinidad entre las series fuera un artefacto estadístico, y la magnitud de los estadísticos obtenidos, −58 para el Equipo 1 y −37 para el Equipo 2, da una confianza muy alta en la solidez de esa relación.
