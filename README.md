# RumiRurak: Diseño de Voladura y Sostenimiento

![RumiRurak](assets/logo.png)

Una sola app con las tres anteriores: perforación y voladura subterránea, diseño de sostenimiento y voladura de superficie.

## Ejecutar

    pip install -r requirements.txt
    streamlit run app.py

Desde el celular: con la PC y el celular en la misma red, abre la dirección «Network URL» que muestra la consola.
Necesita ese servidor encendido; no funciona sin conexión.

## Orden de trabajo

1. **Macizo rocoso**: el único lugar donde se escribe la roca. La leen la voladura subterránea y de superficie, las vibraciones, el sostenimiento, los taludes y los elementos finitos.
2. **Discontinuidades y fallas**: mapeo tipo Dips, familias, cuñas y fallas con su posición en el frente.
3. **Malla y voladura**: avance, chimenea, pique y producción. Pestañas de estructuras (*Daño y sostenimiento* solo en avance):
   - *Fallas en el frente*: taladros que cruzan cada falla, ajuste de carga, posición del cuele y energía que pasa.
   - *Juntas en la malla*: las familias del mapeo proponen cerrar el contorno por lado y las ayudas; tú lo apruebas comparando.
   - En chimenea, pique, slot y producción también están *Fallas* y *Juntas en la malla*. Ahí ubicas cada falla con las coordenadas de esa malla y das el
     azimut de su eje, propio de cada labor (si no lo escribes usa el rumbo de avance). El avance en veta funciona como el de avance.
   - *Daño y sostenimiento*: zona dañada y sobrerotura con la PPV de Holmberg–Persson.
4. **Diseño de la labor**: recibe la sección excavada y la zona dañada.
   **Tajeo y labores (3D)**: dibuja el tajeo con sus galerías, by-pass y crucero, los corta con las familias y fallas registradas, busca las cuñas de cada
   superficie y propone pernos, cables, malla, shotcrete y cimbras. El patrón se edita y el FS se recalcula. Descarga un reporte.
5. **Superficie**: lee la misma roca. Si el tajo está en otra, se activa «El tajo o la cantera está en otra roca» en «Macizo rocoso».
6. **Vibraciones de superficie**: puntos a proteger con su norma, ley del sitio, onda elemental y búsqueda de retardos, onda aérea y daño al talud.
7. **Sostenimiento de taludes**: planos, cuñas, vuelco (solo si es posible), rotura circular, SMR, anclajes, shotcrete, bermas y reporte.
   Recibe de la voladura la profundidad de roca dañada y el método de excavación.
8. **Simulación**:
   - *Elementos finitos en frentes*: el disparo de avance completo, salida por salida, con tus taladros, vacíos, secuencia y fallas.
   - *Elementos finitos en taludes*: una franja del banco con tus filas, retardos, taco, precorte y fallas.
   - *Daño empírico*: Holmberg–Persson, Heelan y energía para varios perfiles de carga a la vez.
9. **Onda elemental** (en Vibraciones de superficie): sintética, de un solo taladro o extraída de una voladura completa, y mapa de vibración en planta.

El proyecto completo se guarda y se abre como un solo JSON desde Inicio. La malla vuelve a calcularse al entrar en su página.

## Vistas 3D

- **Superficie**: banco con cargas (Diseño), fallas y familias (Estructuras), secuencia animada (Salida), energía y daño en volumen (Análisis),
  bolo y corte de roca ornamental. Cada una se alterna con su vista 2D.
- **Malla subterránea**: vista general con fallas, fallas en el frente, daño y rotura a lo largo del disparo.
- **Sostenimiento**: labor, pernos, cimbras, arcos, madera, puntales, shotcrete, tajeo de Mathews, cables, intersección, cargas y eyección.
- **Otros**: discontinuidades con la labor, chimenea slot, VPP según distancia y carga.

Los volúmenes de energía y daño usan los mismos cálculos de los mapas 2D. Con más de 90 taladros se calcula el centro del frente.
Clasificación, Macizo rocoso y mezcla de shotcrete no tienen 3D porque no definen una geometría.

## Criterios propios por validar (todos editables)

| Criterio | Valor inicial | Origen |
|---|---|---|
| Material inerte a cada lado de la falla | 0.25 m | criterio práctico |
| Tramo mínimo de carga | 6 diámetros | criterio práctico |
| Influencia de la falla en el contorno | 0.60 m | criterio práctico |
| Carga del contorno junto a la falla | × 0.6 | un solo caso publicado (0.12 contra 0.20 kg/m) |
| Contorno según el ángulo con las juntas | × 0.90, 0.80 y 0.70 (< 60°, 45° y 20°) | sentido de Worsey (1981); la magnitud es propia |
| Ayudas según la separación de juntas | hasta × 0.70 | casos del cap. 18 del manual; el límite es propio |
| Malla interior según la separación de juntas (chimenea, pique, slot, producción) | hasta × 0.70 | el mismo caso del cap. 18; la carga por taladro baja hasta igualar los kg/m³ |
| Umbral de daño | 1 × σt·Vp/E | teórico; calibrar con monitoreo |
| Umbral de rotura (sobrerotura) | 4 × σt·Vp/E | plantilla del curso |
| Perno | zona dañada + 1 m | extiende el criterio de anclaje del libro |
| Tajeo: zona de falla en una labor | tramo cruzado + 1 m a cada lado | criterio propio |
| Tajeo: Q en zona de falla | Q / 2.5, o / 5 a menos de 50 m | SRF de Barton para una falla abierta |
| Tajeo: fila de cables en la caja techo | actúa como apoyo y divide la altura | hipótesis de prediseño, sin validar |
| Tajeo: falla casi paralela a la caja | la losa hasta la falla se carga completa | criterio propio |
| Tajeo: σ1 inducido en la corona | 1.85 × σh | proporción del ejemplo 17 del libro; cambiar por el modelo numérico |

La energía que absorbe una falla es el valor medio de la tabla 17.2 del manual de López Jimeno. No es una simulación de onda.

## Costo y perforación en producción

Volumen, explosivo, taladros, perforación y costo son de **una sola voladura**. La app original sumaba el costo y la perforación de toda la malla dibujada
y del slot, y los dividía entre el volumen de una voladura. El slot se informa aparte y no entra en ese costo. En taladros largos por tramos (chimeneas, slot
y VCR), a cada pega le toca la perforación de su altura; los accesorios se cuentan completos en cada pega.

## Taludes y vibraciones: de dónde sale cada criterio

- Límites de PPV: USBM RI 8507, DIN 4150-3 y OSMRE 30 CFR 816.67. Daño al talud: Bauer y Calder (1971). Onda aérea: forma de AS 2187.2.
- Planos y cuñas: Hoek y Bray. Circular: Bishop simplificado con Hoek–Brown 2002. SMR: Romana (1985), valores discretos.
- FS objetivo: Wesseloo y Read (2009), extremo alto del rango. Bermas: Ritchie modificado, 0,2·H + 4,5 m.
- Criterios propios: adherencia inicial de 10 % de la UCS con tope de 4 MPa, bulbo mínimo de 1 m en barras y 3 m en cables, y la pirámide de
  roca entre anclajes para revisar el shotcrete.

## Reglas tomadas de publicaciones

| Dónde | Qué se añadió | Fuente |
|---|---|---|
| Malla · Contraste con publicaciones | Juntas por espaciamiento, abertura ≥ 3 mm, RQD y hastial con junta hacia la labor | Singh (2000) |
| Malla · Contraste | Vacío del cuele (1.5·Φ, CVR), alivio de chimeneas ciegas, precorte 12·D | Rouse (2024) |
| Malla · Contraste | Espacio libre al pie de la chimenea · vacíos más largos | Liu y Tran (2000) · Allen y Worsey (2015) |
| Malla · Contraste, Vibraciones | Burden de abanicos (Rustan) y ley de VPP K = 623.87, β = 1.574 | Vishwakarma y otros |
| Luz máxima y roca mala | Curva de luz, altura de falla, pega y carguío por RMR | Pakalnis y otros (2007) |
| Pernos · Fricción | Adherencia por tipo y RMR, efecto del giro | Pakalnis (2007), Barnard (2015), Reardon (2022) |
| Mathews | Clase de dilución con N′ de Potvin | Suorineni y otros (2016) |

Las curvas de luz, dilución y alivio se leyeron de figuras: no son ecuaciones de los autores. La pestaña de contraste solo informa.

## Elementos finitos: cómo funciona y qué se comprobó

Necesita `numba` (está en requirements.txt); corre en el procesador, sin tarjeta gráfica. Malla de cubos de 8 nodos, un punto de integración, tiempo explícito y
bordes de Lysmer.

| Comprobación (tests/test_simulacion.py) | Resultado |
|---|---|
| Onda plana contra v = P/(ρ·cp) | diferencia de 0.01 %; velocidad de onda, 0.6 % |
| Agujero circular con esfuerzo in situ contra Lamé | menos de 6 % a 1.7, 2.1 y 2.9 radios |
| Ensayo 1 de NIOSH (Iverson y otros, 2009), a 0.23, 0.46, 0.69, 0.91 y 1.14 m | 21.9, 11.9, 5.3, 2.7 y 1.6 m/s; midieron 20.1, 4.9, 2.1, 1.0 y 0.9 |
| Ensayo 2 de NIOSH (Onederra y otros, 2013), a 0.30, 0.46 y 0.61 m | 14.5, 6.4 y 3.2 m/s; midieron 25.1, 9.9 y 4.9. Daño denso hasta 1.6 m; midieron 1.45 visible |
| Seis voladuras tamizadas de Bårarp (Ouchterlony y Moser, 2006), sin ajustar | P50 entre 23 % menor y 10 % mayor |
| Velocidad de la cara en cinco voladuras de El Aljibe (Franco, 2022), sin ajustar | 9 a 13 m/s; midieron de 4 a 27 m/s según el punto y la voladura |
| Bloque natural de El Aljibe con 2 fracturas por metro (Bernardini y otros, 2022) | mediana de 0.79 m; FracMan da 0.72 |
| Roca fracturada: Kevitsa y El Aljibe | tabla «Fracturas naturales» |
| Precorte en Chambishi (Huo y otros, 2025) | ver abajo |

Iverson obtuvo la velocidad de la deformación radial (v = c·ε); la comparación usa la misma medida. La amortiguación se ajustó con los dos ensayos de NIOSH: el error
típico es un factor de 2.

| Chambishi, taladro de 76 mm y carga de 46 mm | Límite que dan los autores (m) | App (m) |
|---|---|---|
| Agua, 45 MPa perpendicular | 1.0 | 0.96 |
| Agua, 60 MPa perpendicular | 0.8 | 0.80 |
| Aire, 45 MPa perpendicular | 0.8 | 0.78 |
| Aire, 60 MPa perpendicular | 0.6 | 0.48 |

| Qué incluye | Cómo |
|---|---|
| Amortiguación | viscosidad = 1.0·ρ·Cp·diámetro del taladro; no depende de la malla |
| Esfuerzo in situ | esfuerzo inicial equilibrado por relajación antes del disparo y tras cada salida |
| Agua | presión que descarga el esfuerzo efectivo de la roca y las juntas; en el taladro, el anular se comprime como agua (Tait) |
| Familias de juntas | planos de un elemento, con 5 % de la resistencia y 20 % de puentes si la persistencia es corta; separación mínima 2.5 elementos |
| Resistencia dinámica | 2.5·(tasa)^(1/3) a tracción; 1.5 a compresión |
| Tamaño de fragmento | el menor entre la distancia libre entre grietas y Grady–Kipp, con K_Ic = σt/6.88. Los finos, con Swebrec de b = 2.5 por el P20 y el P80; en roca fracturada, con ley de potencia bajo el P40 |
| Fracturas naturales | cortan los fragmentos con el método de tres líneas de Bernardini y otros (2022); ver abajo |
| Cebo a media columna | ajuste empírico de Chi y otros (2024): −7.7 % en P50; no se simula |
| Pila | esferas con choques, rozamiento 0.7, aire y esponjamiento de 1.35 |
| Proyección accidental | Richards y Moore (2004), tope de Lundborg; reproduce sus tres incidentes |
| Precorte | modelo aparte de unos 3 cm: 0.8 del mayor espaciamiento que une, sin pasar de 1 a 1.6 veces la fórmula de Hustrulid según el esfuerzo (1.6 desde 15 MPa) |
| Carga mínima del precorte | Konya y Konya (2020), ecuaciones 4 a 6 |

| Supuesto propio o por calibrar | Valor inicial |
|---|---|
| Velocidad de grieta | 0.38·Cp |
| Drucker–Prager | pendiente 1.6 la roca sana y 1.2 la rota |
| Caída de la presión entre el taladro y el elemento | exponente 1.5 |
| Gases | exponente 3 sobre 200 MPa y 1.3 debajo; 300 m/s por las grietas |
| Variación de la resistencia | 20 % al azar, siempre la misma semilla |
| Se desprende | roca que sigue a más de 1 m/s en frentes y 2 m/s en taludes; un bloque aislado del banco, desde la mitad, o al final por su peso |
| Heelan | subida de presión de 0.1 ms en 45 mm, proporcional al diámetro |

**Fracturas naturales.** Desde un punto de cada fragmento se busca la primera fractura en tres direcciones; caen al azar, agrupadas en zonas (forma gamma 0.5). Con RQD se
usa Priest y Hudson y cuentan todas; las familias mapeadas y el bloque natural vistos en la cara cuentan el doble, porque la voladura abre fracturas que ahí no se ven. Hasta la v15 se
contaba la mitad. El cambio sale de la tabla «Prueba en minas nuevas», que incluye a Kevitsa y El Aljibe: ya no queda ninguna fila sin usar. La roca de El Aljibe no tiene resistencia publicada: se supuso UCS de 130 MPa y E de 60 GPa. Lo medido en B4, B8, B10 y B12 es el rango de su campaña.

| Voladura | P50 medido (cm) | Sin fracturas | Con fracturas | P80 medido | Con fracturas |
|---|---|---|---|---|---|
| Kevitsa 4.2 × 4.8 | 23–31 | 46 | 23 | 44–56 | 40 |
| El Aljibe B9 | 18 | 41 | 28 | 43 | 45 |
| Kevitsa 3.7 × 4.3 | 21–28 | 40 | 21 | 41–49 | 36 |
| El Aljibe B8, B10, B12 | 16–29 | 41–54 | 28–38 | 40–53 | 45–62 |
| El Aljibe B4, B6 | 9–15 | 31 | 28–29 | 25–43 | 43–44 |
| Tajeo en abanico (Lapčević y otros, 2023), con taladros paralelos equivalentes | 45–51 | 26 | 24 | 66–73 | 37 |

El Aljibe usa las fracturas por metro medidas en la pared, sin el factor de 2.

**Prueba en minas nuevas.** Las 104 voladuras de banco de Hudaverdi, Kuzu y Fisne (2012), con ANFO y P50 medido en fotos, se simularon con la v15 sin tocarla. Salió 1.75 veces más
grueso que lo medido. Se supuso UCS = E/300, σt = UCS/10 y 2.6 t/m³, porque el artículo solo da E. P50 calculado entre medido, mediana por sitio:

| Sitio | v15 | v16 |
|---|---|---|
| Bårarp (masiva, no cambia) | 0.83 | 0.83 |
| Kevitsa | 1.07 | 0.85 |
| El Aljibe | 1.65 | 1.35 |
| Miami | 2.19 | 1.26 |
| Dongri-Buzurg | 0.62 | 0.55 |
| Özmert | 1.56 | 1.29 |
| Akdağlar | 1.64 | 1.47 |
| Soma | 2.17 | 1.78 |
| Mrica | 2.68 | 2.26 |
| Error típico, cada sitio pesa igual | factor 1.92 | factor 1.69 |

Al elegir el número de fracturas con ocho sitios y probar en el noveno, el error también es 1.69. Contar 3 o 4 veces daría 1.63, pero empeora Kevitsa y Dongri-Buzurg.
Corregir por resistencia, energía o factor de carga empeoró los sitios no usados, así que no se incluyó. El rango probable de la app (0.45 a 1.2) contiene 83 % de las 111 voladuras en roca
fracturada, pero ninguna de Dongri-Buzurg y 42 % de Mrica.

**Hudaverdi y otros (2012)** está en «Voladura de superficie» para roca de E entre 9.5 y 32 GPa. En las 104 voladuras, el error típico es un factor de 1.31 con sus dos ecuaciones, pero se
ajustó con esas mismas minas. La ecuación para roca de módulo alto no se incluyó: en Kevitsa da 4.5 cm y midieron 23 a 31.

**Triturado, Esen y otros (2003)** está en «Daño empírico». En El Aljibe es cerca de 0.3 % de la roca: no explica los finos que faltan en B4 y B6.

**Tajeos en abanico.** «Fragmentación (P80)» puede simular una fila de taladros paralelos equivalentes a los anillos. Se comparó sin ajustar con dos estudios españoles de tajeos por
subniveles con taladros de 89 y 102 mm (Rocha y otros, 2017; Cebrián y otros, 2017, mina MATSA). No publican E ni densidad: se supusieron 40 a 60 GPa y 3.5 t/m³. En MATSA tampoco dan el
RQD: se supuso 45 %. En Rocha no dan la malla: se usó la estándar de MATSA.

| Caso | P20 medido / calculado (cm) | P50 | P80 |
|---|---|---|---|
| Rocha, RQD 36 % | 2.8 / 2.8 | 12.6 / 10.5 | 30.3 / 21.2 |
| Rocha, RQD 55 % | 7.0 / 3.4 | 18.2 / 12.3 | 32.2 / 23.3 |
| MATSA, malla estándar | 1.5 / 3.1 | 9.3 / 11.7 | 24.4 / 22.9 |
| MATSA, alta energía | 1.2 / 2.8 | 6.6 / 10.3 | 18.1 / 19.8 |

En MATSA el P50 bajó 29 % con alta energía; el modelo solo da 12 % y Kuz-Ram, 21 %. Cambiar E entre 25 y 70 GPa o la densidad entre 3.0 y 4.5 t/m³ mueve el P50 menos de 10 %. Con roca muy fracturada mandan las juntas y la carga pesa poco en el cálculo.

**Finos en roca fracturada.** Bajo el P40 la curva sigue P = 0.4·(x/x40)^(2/3), de Lownds (1996). El exponente sale de su teoría, no de un ajuste. En doce casos el error típico del P20 bajó de
un factor de 2.71 a 2.11. Empeora en Kevitsa y en la roca con RQD de 55 %. En roca masiva se mantiene Swebrec.

**Cebo doble (Zhang, 2014).** Solo se cita como recomendación: no midió fragmentos. La rotura de la ceja sí: de 3.0 a 2.1 m con burden de 3.5 m, en pruebas anteriores de la misma mina.

**Edificios de varios pisos.** «Vibraciones de superficie» estima la deformación del muro. Con los datos de Dowding y otros (2015) da cerca de 14 microdeformaciones; midieron unas 12.

**Carga según Q, Chakraborty y otros (1994)** está en la simulación de frentes, como referencia de campo. El artículo no mide fragmentos en labores.

**xP-frag** (Ouchterlony y Sanchidrián, 2019; Sanchidrián y Ouchterlony, 2017) está en «Voladura de superficie». Los parámetros se leyeron de las figuras 15 y 16 del
artículo, así que llevan un error de lectura de pocos por ciento. En Bårarp, con 25 ms supuestos entre taladros, el error mediano es de 20 %.

## Cuadros de madera

El cuadro se ajusta al tipo de galería de la malla, con la sobrerotura si se elige. También se puede partir de la **luz libre** que se necesita: la app
calcula la excavación. Las fórmulas son las del libro; con sombrero a todo el ancho y postes verticales da el ejemplo 12.

| Qué hace | Fuente |
|---|---|
| Poste flexionado por el empuje del hastial, K·σv·L²/8, con K de Sheorey. Se usa el mayor entre ese momento y el del sombrero | Huillca, tesis UNSAAC (Chalhuane) |
| Postes a 86° (4° de la vertical), patilla de 0.30 m, espiga de 12 × 16 cm en Ø 8" | Huillca |
| Costo por metro editable. La madera se cobra completa a cada cuadro (3 puntales) | Huillca, tablas 10 a 15 |
| Vida útil con y sin corteza, en seco y en húmedo | Otiniano, tesis UNT (La Shole) |
| Resistencia a la mitad con más de 20 % de humedad, solo para los valores del libro | Otiniano (citas); IC 6691 |
| Topes en las uniones; aviso si el encribado carga al centro del sombrero | IC 6691 |
| Castillos: carga contra acortamiento, relación de aspecto de 2.5 a 5 | Barczak y Gearhart (1993) |
| Esfuerzos admisibles de los grupos A, B y C | Norma E.010 |

| Uniones: destaje y espiga, entalladura simple, con chaflán, doble y boca de lobo, con medidas de corte | MARSA; INGEMMET |
| Corte en el sombrero rebajado: V / (0.75·An) · (D / dn)² | Regla de la NDS para vigas entalladas en el apoyo |
| Espaciamiento y forma del cuadro según el RMR | MARSA, págs. 13 a 16 |
| Cuadro cojo, solera, encostillado, límite de 10 pies por pieza | MARSA |
| Chimeneas con square-set de uno y dos compartimientos: medidas, cortes y maderas de 3 m | MARSA, págs. 28 a 33 |
| Puntales: hasta 12 diámetros de largo, cabeza adelantada en labores inclinadas | MARSA, págs. 34 a 36 |

MARSA: Baca Huamán (2007), Manual de capacitación para enmaderadores. INGEMMET: INGEMMET, SOFREMINES y OIT (1980), Formación de mineros, tomo II.

El rebaje de la unión también decide el diámetro. Con «Solo el corte del libro» se vuelve a la fórmula original, que usa 0.75·A y no descuenta el rebaje.

No se usó la tabla de resistencia de puntales de MARSA (pág. 35): dice toneladas, pero un puntal de 4" y uno de 9" salen casi iguales. Los números se
comportan como esfuerzos, no como cargas. Los ensayos de flexión del INGEMMET (pág. 25) dan una rotura cercana a 800 kg/cm²: los 280 del libro dejan una
reserva de 2.8 con madera sana.

La tabla 10 de Chalhuane reparte los tres puntales de un cuadro entre 2.5 cuadros; por eso publica US$ 78.83 y la app calcula cerca de US$ 109.

Criterios propios: 5 cm para topes, aviso de vacío desde 0.60 m, contacto de 60 % del poste cuando no se elige una unión y sobre la solera, roce de 0.30 entre maderas, patilla de 0.20 m del cuadro cojo en la caja, encribado de 0.35 m, carga a 15 cm del eje cuando se
topea sobre los postes, y la dureza del eucalipto (estimada con otras maderas). La regla de la NDS es para sección rectangular y aquí se aplica al
área neta del redondo. No se calcula la rigidez conjunta de encribado
y roca. Cimbras y arcos noruegos se siguen calculando con bóveda semicircular; la app lo avisa.

## Subir una versión nueva a Streamlit Cloud

1. Borra del repositorio los archivos viejos y sube los nuevos con sus carpetas. GitHub acepta 100 archivos por carga desde el navegador.
2. En la app: Manage app → ⋮ → Reboot app.

La página de inicio muestra la versión. Si quedaron archivos de otra, la app los nombra (compara con `MANIFIESTO.txt`). Las pruebas van en un zip aparte.

## Correcciones de la versión 18

| Dónde | Qué cambió |
|---|---|
| Kuz-Ram de «Taladros largos (libro)» | Usa Kt^(−0.8), la forma de Kuznetsov. El libro imprime +0.8: con 0.35 kg/m³ daba 6.5 cm en vez de 34.7 |
| Burden con cartuchos (Langefors, Torbica, Pearse, Rustan) | Diámetro equivalente a la carga que entra, √(4q/(π·ρe)). Antes usaba el del taladro |
| Pernos de fricción en «Diseño de la labor» y en cuñas | Manda la menor entre el acero y la adherencia de Pakalnis y otros (2007) y Barnard y otros (2015). Split Set hasta 3 m. El de 35 mm toma la adherencia del de 39 mm |
| Altos esfuerzos | Demanda en kJ/m², con el área del bloque. En el piso la demanda no baja de cero |
| Arcos noruegos | Mu = 1.7 × momento de servicio (E.060, empuje de terreno); se puede cambiar |
| Daño al shotcrete | d = √Q·(K/Vcrit)^(1/α), la ley del secuenciamiento |
| Abanicos | El primer anillo queda a un burden completo de la cara libre |
| Shotcrete con aire incorporado | Aire total de ACI 211.1, exposición moderada |
| Castillos de madera | No calcula sobre 3.1 m: la correlación daba resistencias negativas |
| Proyecto guardado | Incluye la sección de la labor |

## Modelo de finos en todas las mallas (versión 19)

Bajo el P40 la curva sigue P = 0.4·(x/x40)^(2/3) (Lownds, 1996). Casi siempre da más finos que Kuz-Ram; si la uniformidad n es menor que 2/3 (mallas fuera de rango) da menos. No cambia el P50, el P80, el P99 ni el burden óptimo. Se puede apagar en cada pantalla.

- **Subterránea** (avance, chimenea, pique y producción): Kuz-Ram, KCO y la ruta de aprendizaje automático, en «Fragmentación (P80)».
- **Superficie**: Kuz-Ram en todos los módulos con malla. En la rampa se calcula fila por fila y se mezcla por volumen; en la escollera se usa el reparto de la tabla 20.10 y la ley solo reparte los finos (menos de 50 kg); en la prevoladura la curva es orientativa. xP-frag se ajustó con finos medidos hasta el P5: solo debajo sigue la ley. Roca ornamental y taqueo no tienen malla de voladura con granulometría.
- **Elementos finitos**: encendido con roca fracturada y apagado en roca masiva, donde los tamices de Bårarp dan la razón a la curva sin la ley.

Contraste: diez curvas medidas (Kevitsa, El Aljibe, Rocha y MATSA), cada una con su P50 y su P80 medidos. El P20 calculado entre el medido pasa de 1.25 a 1.00 en promedio, pero el error típico por voladura casi no cambia (factor 1.32 a 1.31): mejora en siete y empeora en las dos de Kevitsa y en Rocha con RQD de 55 %. No hay granulometrías medidas de avances, chimeneas ni piques.

## Elementos finitos en chimeneas, piques y producción (versión 20)

Dos páginas nuevas en «Simulación». Usan los taladros, cargas, vacíos, secuencia, fallas y juntas del último diseño hecho en «Malla y voladura».

- **Chimeneas, piques y slot**: los siete métodos de chimenea, los siete de pique y el slot. Las cargas de más de 5 m se cortan a los 4 m de abajo. En el banqueo de pique la otra mitad del fondo va más baja; en la espiral, el escalón se representa con una ranura.
- **Producción**: los nueve métodos. Abanico con anillos completos y galería; VCR con las cargas del fondo y el patrón repetido a lo largo; paralelos de hasta 9 m con su largo completo; más largos, una rebanada a media columna entre dos planos de simetría y con la columna corrida.
- Rompiendo hacia arriba (chimenea, VCR, realce), los cuerpos de roca rota de dos elementos o más caen por su peso.

**Sensibilidad** (diseños por defecto). LBH: P50 de 40, 39 y 32 cm con elementos de 30, 20 y 15 cm. Abanico: P50 de 46, 43 y 34 cm con 27, 24 y 17 cm, y entre 69 y 75 % de roca arrancada. Realce en 2 m de ancho con taladros de 38 mm: con burden de 1.32 m casi no rompe y con 0.55 a 0.7 m sí.

Tiempo calculado: en producción se usan 20 ms; con 40 ms casi no cambia, pero con 10 ms el modelo cuenta como suelta roca que solo vibra y exagera la rotura de cajas. En piques y chimeneas, la roca arrancada cambia de 5 a 20 puntos según el tiempo y el umbral de velocidad. La página no calcula hasta dónde sube el escombro en un pique.

**Sin contraste** con mediciones: chimeneas con cuele, banqueo, corte y relleno, y rotura de cajas. Cajas y mineral usan la misma roca. En ejes inclinados se omite el esfuerzo cortante in situ.

## Contraste con ensayos publicados (versión 21)

| Caso | Medido | Elementos finitos |
|---|---|---|
| Cráter de 3 kg, skarn (Liu y otros, 2018): profundidad crítica | 1.7 a 1.9 m | 1.1 a 1.5 m con la tracción de laboratorio; 1.7 a 1.9 m con el 70 % (ajustado aquí) |
| Mismo ensayo: volumen a la profundidad óptima | 2.0 m³ | 6.8 m³ con umbral de 1 m/s; 2.6 m³ con 2 m/s |
| Cráter de 0.15 kg, gneis fracturado (Huang y otros, 2025): profundidad crítica | 1.05 a 1.15 m | 0.35 a 0.55 m con el 100 %; 0.75 a 0.95 m con el 30 % |
| VCR de Luossavaara, 165 mm (Niklasson, 1985): avance por disparo en cuatro módulos | 2.4, 3.1, 3.0 y 2.6 m | 2.1, 2.5, 2.9 y 2.4 m con el 70 % (sin ajustar) |
| Misma VCR: K50 | 0.10 a 0.18 m | 0.20 a 0.24 m con RQD de 90 % (la mina informa 80 a 100 %); 0.34 a 0.42 m como roca masiva |
| Pique de 4.6 m, URL (Mohanty y otros, 1990): avance | 90 a 96 % | 93 a 96 % de roca arrancada |
| Chimenea de 12 m en cuatro rebanadas (Liu y otros, 2018): sección a 3, 6 y 9 m | 44, 32 y 9 m² | 83, 73 y 83 m²: no reproduce el congelamiento |

En el pique se supusieron las densidades de carga y las propiedades del granito, que el paper no da; en la VCR, el orden de salida, la VOD, el módulo (de Vp = 6000 m/s) y un esfuerzo de 3 MPa. Las secciones medidas de la chimenea se leyeron de la figura 7d.

Por eso los métodos por cráter usan el 70 % de la tracción de laboratorio y los demás, el 100 %. La chimenea VCR de ejemplo ya no depende de la malla: 96 a 97 % de roca arrancada con elementos de 9 a 15 cm; antes, de 1 a 92 %.

También son nuevos el cálculo de E_t y Δo desde un ensayo de cráter propio, la alerta de confinamiento en vetas (An y otros, 2018; modelo numérico, taladro de 45 mm, escalado con la raíz de la carga por metro, lo que es un criterio propio) y el retardo mínimo entre rebanadas.

## Un solo macizo rocoso (versión 22)

- Hasta la versión 21 la voladura de superficie guardaba su propia copia de la roca y la malla subterránea repetía los campos en su barra lateral. Era posible diseñar cada parte con una roca distinta sin notarlo.
- «Macizo rocoso» reúne ahora la roca de la labor, las dos cajas (si son distintas del mineral), la roca de superficie (si es otra), la ubicación de la labor y las constantes de daño. Los demás módulos la muestran sin poder cambiarla.
- La roca donde se excava la labor (mineral, caja techo o caja piso) vale para la malla, los elementos finitos y el sostenimiento. En el tajeo, cada caja se revisa con su propia roca en el gráfico de estabilidad.
- En su módulo quedan las familias y fallas del banco, la volabilidad de Lilly, la profundidad, K y el rumbo, porque dependen del sitio. Profundidad, K, rumbo y la ley de daño son un mismo dato en toda la app.
- Los proyectos y diseños anteriores abren con su roca. Si la de superficie era distinta, queda como roca propia de superficie y la app lo avisa.

## Taladros largos: una sola malla (versión 24)

- Los tres métodos de taladros largos (gran diámetro, vetas angostas y abanico) son ahora uno. En cada anillo se corta la veta con el plano perpendicular a la galería, con su potencia, buzamiento y rumbo.
- Primero se trazan taladros paralelos a las cajas desde donde el carrusel cabe en la galería. Si no cubren la veta, se completan con abanico (mixta) o se reemplazan. Se elige la malla con menos metros entre las que cubren al menos 93 % de la sección. Se cuenta como cubierta la roca a menos de 0.56 espaciamientos de un taladro (0.65 hasta la versión 24). El 93 % es criterio propio.
- Se perfora desde la galería superior, la inferior o las dos, y cada una puede estar corrida respecto a la veta. Fuera de la veta el taladro no lleva carga.
- Si el rumbo de la veta y el azimut de la galería difieren, cada anillo se diseña aparte. Con más de 45° el tajeo pasa a transversal y los anillos se inclinan hasta 30° para seguir los contactos.
- La cámara slot no pasa del ancho de la galería: los primeros anillos abren el resto. Ese confinamiento se avisa, no se calcula.
- El burden inicial sale del consumo específico de López Jimeno para subniveles. El corte superior de todo el ancho queda en VCR; con galerías de hasta 20 m también se puede representar aquí.

## Simulación de toda la malla (versión 24)

- Producción, chimeneas, piques y taludes se pueden simular enteros, con elementos más grandes, o por partes con más detalle. Los frentes ya se simulaban enteros. La vista «Toda la malla (3D)» muestra el hueco salida por salida. Los taladros de más de 9 m en banqueos se siguen viendo como rebanada.
- Error corregido: si los retardos se encadenaban a menos de la ventana de cálculo, toda la voladura se resolvía como una salida y la roca rota quedaba en su sitio hasta el final. En un tajeo de 16 anillos arrancaba 24 %; resuelto por tandas, 83 a 88 %.
- Efecto del tamaño de elemento: en tajeo, 83 % con 2.5 elementos por burden y 84 % con 4. En un banco de 12 m, 67 % con 0.78 m y 70 % con 0.50 m.
- Los esfuerzos in situ quedan apagados al simular varias filas de un tajeo: el modelo libera de golpe la tensión de las cajas y exagera su rotura (de 0.3 a más de 2 m). No está resuelto para varias filas; con una sola fila sí coincide con lo publicado (ver versión 25).
- No hay mediciones de un tajeo completo para contrastar estos resultados.

## Siete papers de taladros largos (versión 25)

| Paper | Qué se comparó o tomó | Resultado |
|---|---|---|
| Nong y otros (2025), Aegis | Radio de rotura por Holmberg–Persson hasta 4 veces la VPP crítica, con los datos de la mina | Ø 76 mm: 0.81 m contra 0.95. Ø 89 mm: 1.05 contra 1.02 |
| Nong y otros (2025) | Alcance de un taladro para contar roca cubierta: traslape de 2 a 12 % | 0.56·S en vez de 0.65·S |
| Khodayari y otros (2026), Ernest Henry | Kuz-Ram en un anillo de Ø 102 mm, según la orientación de las juntas | P50 de 18 a 22 cm contra 22 medidos; P80 de 34 a 42 contra 39 |
| Nong y otros (2025) | Kuz-Ram en Ø 76 mm, burden de 2 m (largo y carga del taladro supuestos) | P50 de 18 cm contra 12; P80 de 33 contra 29 |
| Khodayari y otros (2026) | Regresión propia para abanicos | En la pestaña de fragmentación, solo dentro de su rango (Ø 89 a 114 mm, burden de 2.2 a 3 m) |
| Vishwakarma y otros, Rampura Agucha | Tres taladros de 102 mm simulados con burden de 2 a 6.6 m | VPP a 5.5 m: 1.7 a 1.9 m/s contra 2.7 de su ley, que usa 203 kg por retardo; con los 149 kg de los tres taladros su ley da 2.2. Volumen máximo: su modelo a 4.1 m; el de la app a 4.6 m con elementos de 30 cm y sin máximo hasta 6.1 m con 20 cm |
| Hong y otros (2023), Kaiyang | Contorno de una labor de 4.2 × 3.5 m con esfuerzo horizontal de 20 a 40 MPa | Hastial +25 % (allí +22 a 24 %); techo −36 % (allí −21 a −31 %). Con esfuerzo igual en todas las direcciones su modelo sube hasta 30 MPa y luego baja; el de la app baja desde el inicio |
| Ricketts y otros (2021), Pope John | Dilución en vetas de 0.2 a 0.5 m | Ancho mínimo del tajeo, dilución planeada y socavación de cada caja. Sus coeficientes no se usan: 8 tajeos y significancia de 0.22 |
| Ramanathan, vetas de 45 a 60° | Altura, burden, tiempos y ancho de galería | Filas en «Contraste». Pide galerías de 6.4 a 7.5 m; con la geometría de la app bastan 3.8 a 6.8 m centradas, o 3 m si se corre la galería sobre la prolongación de la veta |
| Perry y otros, Musselwhite | Tajeos transversales | Aviso de taladros casi horizontales arriba del anillo |

- No uses el simulador para estirar el burden: con elementos finos no ve la caída de volumen que otros modelos ponen después de 40 diámetros.
- Ramanathan y Khodayari son modelos, no mediciones. Perry y Ricketts dan resultados de una sola mina cada uno.

## Qué RMR usa cada fórmula (versión 26)

En «Macizo rocoso» se guarda el RMR89 básico, y aparte el ajuste por orientación de la labor. Con el interruptor «Mi mapeo está en RMR76» se escribe el de 1976. La versión depende de con cuál se calibró cada fórmula, no de si la mina es subterránea o superficial.

| Fórmula | RMR |
|---|---|
| Q = e^((RMR − 44)/9); luz, pega y pernos de Pakalnis (2007); Serafim y Pereira (1983) | 76 básico |
| Unal (1983) | 76; en la labor, con el ajuste por orientación |
| Bieniawski (1989), α del Cuadro 14, MARSA | 89; en la labor, con el ajuste por orientación |
| GSI = RMR − 5 | 89, en seco |
| SMR (Romana, 1985) | 89 básico |
| JSF, Ashby, tiempos por metro, factor de carga | 89 básico; las fuentes no aclaran la versión |

- RMR76 = RMR89 − 5 es exacto en seco. Con agua la diferencia es menor, así que el valor queda del lado seguro.
- Hasta la versión 25 todas usaban el RMR89, y la calculadora guardaba el RMR ya ajustado por orientación: el SMR lo descontaba dos veces.
- Al abrir un proyecto anterior, si el Q era el estimado con el RMR se recalcula. El RMR no se toca, porque no se puede saber si ya llevaba el ajuste.
- Los ejemplos del libro usan un solo RMR y se conservan así.
- También se corrigió «Diseño de la labor»: la altura cargada mostraba la longitud mínima del perno y esta salía 0. Los pernos elegidos no cambian, porque el cálculo interno usaba el valor correcto.

## Pernos plegables y sostenimiento dinámico (versión 27)

Dos páginas nuevas en «Sostenimiento». Leen la roca de «Macizo rocoso» y la sección de «Malla y voladura». No agregan archivos: están en `pernos.py` y `altos_esfuerzos.py` (cálculos y vistas).

**Pernos plegables (labores angostas)**, estático. Revisa si el perno entra según el espacio libre, y da largo, malla, posición del doblez y barrenos. Prefiere la barra rígida si cumple. Se bloquea si σ/σci pasa de 0.37 en esa pared o si se vieron estallidos.

**Sostenimiento dinámico**, sin registros sísmicos. Cubre galerías, vetas angostas, intersecciones, labores junto a tajeos, corona de corte y relleno, pared de pilar, chimeneas y piques. No cubre el tajeo vacío ni el colapso de un pilar entero.

| Paso | Fórmula | Fuente |
|---|---|---|
| Inicio del estallido y roca rota | df = a (1.37·σ/σci − 0.51) | Kaiser y Malovichko (2022) |
| Movimiento y velocidad | δ = profundidad × esponjamiento; v = δ / duración | Kaiser y Malovichko (2022) |
| Energía | ½·γ·(roca fracturada + ½ estallido)·v², más el peso que baja en el techo | Kaiser y Malovichko (2022); Kaiser y Cai (2012) |
| Evento lejano (opcional) | ½·γ·(roca fracturada + estallido)·PGV² | Kaiser y Moss (2022) |
| Capacidad que queda | carga media × desplazamiento que le resta a cada perno, más la superficie | Kaiser y Moss (2022); Cai y Kaiser (2018) |
| Enlace débil | el perno solo cuenta si la superficie resiste su carga bajo la placa | Cai y Kaiser (2018), 4.6.3 |
| Factores de seguridad | desplazamiento 1.5, carga 1.5, energía 2.25, en el punto donde la demanda toca la capacidad | Kaiser y Moss (2022) |

Contraste con los ejemplos publicados:

| Ejemplo | Publicado | App |
|---|---|---|
| Estallido de 0.75 m, 5 %, 25 ms, 30 mm previos | 68 mm y cerca de 2.8 kJ/m² | 67.5 mm y 2.7 |
| Evento de 2 m/s sobre 1.5 m de roca | 8.3 kJ/m² | 8.3 |
| Cuatro tipos de perno, energía total | 19.0 kJ/m² | 19.4 |
| El mismo con cables a 75 mm | 30.3 kJ/m² | 30.6 |
| Lo que queda a 100 mm (base, cables a 75 y a 125 mm) | 1.6, 7.2 y 12.8 kJ/m² | 1.7, 7.4 y 13.0 |
| Ley de Hedley, magnitud 2.5 a 90 m | 65 mm/s | 64 |

Criterios propios, todos editables: 10 mm de deformación extra por cada m/s del evento lejano (hay un solo ejemplo publicado), aumento de esfuerzo de 1.5 junto a un tajeo, anclaje mínimo de 0.8 m detrás de la roca rota, perforadora de 0.70 m y malla mínima de 0.60 m en labores angostas.

- Los esfuerzos son elásticos y de sección circular. Si tienes un modelo numérico, escribe su valor.
- Las capacidades de Cai y Kaiser (2018) salen de un borrador de distribución limitada. No subas ese PDF al repositorio.
- No hay ensayos de impacto de pernos con muesca: los plegables no se ofrecen para carga dinámica.

## Validación de punta a punta (versión 36)

Se manejó la app como un usuario (macizo, malla, P80, vibración, sostenimiento, tajeo, superficie, talud, elementos finitos, guardar y abrir) con minas publicadas, sin ajustar nada para cada caso. Aparecieron fallas que las
comparaciones por módulo no mostraban.

**Qué se corrigió**

| Falla | Qué pasaba | Ahora |
|---|---|---|
| Carga que no cabe en el taladro (cuele de cuatro secciones) | La ecuación de q₀ podía pedir hasta 2.5 veces la carga por metro que entra. Con ANFO, Ø 48 mm y roca de 200 MPa ponía 6.3 kg donde caben 5.5 | El burden del arranque baja hasta el que rompe la carga que cabe, la malla se rehace y se avisa |
| Lo mismo en cueles en V, abanico y piramidal | Las reglas de López Jimeno suponen el taladro lleno (990·D²); con cartuchos pedían hasta 3.1 veces más | Usan el diámetro equivalente a la carga que cabe |
| Avance de los cueles en ángulo | Podía contar el 100 % de lo perforado | No pasa de la eficiencia de voladura que se escribe |
| Uniformidad de Kuz-Ram en abanicos | Trataba la boca sin carga como taco de banco: P80 entre 1.7 y 4 veces el medido | Usa la parte de la sección que cubren las cargas |
| Factor de roca A en superficie | Usaba la dureza de Mohs y la malla subterránea la de Cunningham: la misma roca daba A distinto | Las dos usan Cunningham (1987). Se puede volver a Mohs en «Análisis» |
| Módulo E | Tope de 120 GPa; Kevitsa publica 127 | Hasta 200 GPa |
| Aviso de «el límite es 25 kg» | Salía aunque nadie hubiera calculado un límite | Solo si el límite viene de «Vibraciones» o lo escribes |

De 1 872 diseños de avance comparados con la versión 35, los 1 164 con cuele recto que ya cabían quedaron idénticos.

**Tajeo en abanico** (calculado entre medido, con el burden y el S/B que publica cada mina)

| Caso | P80 v35 | P80 v36 | P50 v36 |
|---|---|---|---|
| Nong y otros (2025), Ø 76 mm, tres tamaños de tajeo | 2.3 a 3.1 | 1.3 a 1.6 | 1.8 a 2.0 |
| Ernest Henry, Ø 102 mm, dos tamaños | 1.7 y 2.4 | 1.2 y 1.4 | 1.3 y 1.4 |
| MATSA, tres mallas (no se usaron para corregir) | 2.2 a 4.0 | 1.5 a 2.4 | 2.3 a 3.6 |

La mina de Nong no publica el tamaño del tajeo ni MATSA el RQD, E y densidad: se supusieron. El sesgo que queda viene en buena parte de la carga: con esas mallas la app pone de 246 a 312 g/t y las minas informan de 370 a 590.
«Abanico: la carga empieza donde los taladros se separan» (0.5 por defecto) lo controla. Con 0.25 da 492, 415, 392 y 479 g/t contra 590, 400, 370 y 450, y el P80 queda en 0.99, 0.87, 1.61 y 1.38 veces el medido. No se cambió el valor inicial
porque más carga también es más dilución. Las filas de Nong y de Khodayari de la versión 25 son del módulo aislado, con la carga de la mina.

**Banco.** 74 voladuras; P50 calculado entre medido, mediana (error típico):

| Sitio | Mohs 5 (v35) | Cunningham (v36) |
|---|---|---|
| Kevitsa, 5 áreas de referencia (UCS 212 MPa) | 0.62 (× 1.61) | 0.87 (× 1.18) |
| Bårarp, 7 tamizadas (UCS 237 MPa) | 0.53 (× 1.95) | 0.69 (× 1.52) |
| Seis minas de Hudaverdi y otros (2012), 62 (E de 10 a 32 GPa) | 0.42 a 3.74 | 0.41 a 3.66 |
| Error típico, cada sitio pesa igual | × 2.08 | × 2.00 |

En Kevitsa el P80 pasa de 0.56 a 0.78 veces el medido. En roca blanda no cambia casi nada y el error sigue siendo grande, sobre todo en Miami (3.7) y Dongri-Buzurg (0.4): calibra con «Corrección del factor de roca».

**Frentes**

| Caso | Medido | App |
|---|---|---|
| Atacama Kozan, 5 × 4 m, 3.8 m, ANFO Ø 48 mm (Segura y otros, 2026) | 48 cargados + 3 vacíos; P80 58 cm; sobrerotura 34 % | 39 a 44 + 3; 20 a 25 cm; 8 a 13 % |
| La misma, emulsión Ø 51 mm | 46 y 44 + 3; P80 29 cm; sobrerotura 27 y 7 % | 37 a 39 + 3; 22 a 25 cm; 11 a 20 % |
| Inclinados de Chakraborty y otros (1994), 5.4 × 3.9 m, factor de carga con Q de 24, 9, 4 y 0.8 | 2.4, 1.3, 1.1 y 1.0 kg/m³ (su ajuste) | 1.5, 1.3, 1.1 y 0.9 |
| Los mismos, avance con taladros de 2.3 m | 1.0 a 2.1 m, 1.45 en promedio | 2.19 m |
| Wolverine, 4.5 × 4.6 m (Yugo y Shin, 2015), factor de carga | 0.4 a 0.5 kg/t | 0.34 a 0.36 kg/t |

Kozan no publica su roca: el rango es con tres rocas supuestas, de 80 a 200 MPa. Con ANFO tenían agua en los taladros y la app no representa ese caso. La app no predice el avance: usa la eficiencia que escribes. Tampoco la sobrerotura
por geología, que en Chakraborty llegó a 2 m en el techo de las zonas malas.

**Sin comprobar.** Sostenimiento (ningún paper da a la vez la malla y el sostenimiento medido), dilución de un tajeo completo y taludes. En Superficie la densidad y la VOD del explosivo son fijas.

Pruebas: `pytest -q tests/test_cadena.py`, en el zip de pruebas.

## Límites

- El vuelco no tiene FS ni fuerza de anclaje. El agua se simplifica como un porcentaje; no hay flujo ni superficie freática.
- La superposición de ondas compara secuencias; no reemplaza el monitoreo.
- En VCR y cuele cráter el espaciamiento y la carga los fija el cráter: las juntas y las fallas solo generan avisos.
- En tajeos sin recorte, las juntas casi paralelas a las cajas solo se avisan. El ELOS y la dilución se calculan antes del ajuste por fallas.
- El ajuste por fallas vale para la pega dibujada: en chimeneas y piques hay que repetirlo en cada pega.
- Las fallas no modifican solas el RMR ni la carga de diseño del sostenimiento.
- Elementos finitos: el daño se ajustó con concreto, no con tu roca. Las grietas y juntas tienen el ancho de un elemento. En roca
  fracturada el P50 medido fue de 0.45 a 1.2 veces el calculado en 83 % de las voladuras de banco y de 0.6 a 2 veces en cinco casos de tajeo; en frentes solo hay un P80 medido, el de Atacama Kozan (versión 36); faltan finos cuando la roca es friable. La simulación no recoge el
  efecto de iniciar a media columna, ni con elementos de 16 cm. Bajo el piso del banco excava de 1 a 2 m más que el fondo de los taladros en las filas de atrás. El agua es una presión fija: no fluye ni se drena con el disparo.
- Las simulaciones no se guardan en el JSON del proyecto: hay que repetirlas.
- Prototipo académico: todo diseño debe revisarlo un ingeniero responsable.

## Código

`app.py` navegación · `comun/` datos compartidos, memoria y proyecto · `nucleo/` fallas y daño · `core/` malla subterránea ·
`calculos/` y `vistas/` sostenimiento · `superficie/` superficie · `paginas/` páginas · `tests/` pruebas (`pytest -q tests`)

## Nombre, logo y colores (versión 28)

El nombre está en un solo lugar: `calculos/__init__.py`. El logo tiene tres recortes en `assets/`: `logo.png` (Inicio), `barra.png` (menú superior y PDF) e
`icono.png` (pestaña del navegador). Los colores están en `.streamlit/config.toml`, con un tema claro y uno oscuro. Los cálculos no cambian y los proyectos
guardados con versiones anteriores se abren igual.

## P80 con ML en superficie y dilución por voladura (versión 29)

**Modelo ML híbrido.** Sigue siendo la ruta B de «Fragmentación (P80)» en subterránea y ahora también está en «Voladura de superficie», sección Análisis. Las dos usan
`comun/ml_ui.py`: cargan un `.joblib` o `.pkl` (el modelo solo, un Pipeline o un diccionario con modelo, escalador y variables), emparejan cada variable con un dato de la app o con un
valor fijo, avisan si el diseño sale del rango de entrenamiento y buscan burden y S/B con Evolución Diferencial. El modelo no se guarda en el proyecto. Si necesita XGBoost o LightGBM, hay que
agregarlos a `requirements.txt`. El indicador P80 de arriba, el resumen y el reporte siguen siendo de Kuz-Ram.

**Dilución por voladura.** Pestaña de «Malla y voladura» en producción. Antes solo se calculaba con cajas distintas del mineral; ahora siempre.

| Qué hace | Criterio |
|---|---|
| Rotura de la caja | Holmberg–Persson hasta n veces la VPP crítica de esa roca (n = 4, plantilla del curso) |
| Lectura del ELOS | rangos de Clark y Pakalnis (1997) |
| Rango probable | error lognormal de la PPV, factor de 2 sin calibrar (criterio propio); desviación de diseño tomada como dos desviaciones estándar (criterio propio) |
| Distancia al contacto | mínima por el ELOS aceptado; máxima para que el mineral se rompa hasta el contacto |
| Calibración | despeja n con paredes medidas por CMS de ELOS menor de 0.5 m |

No incluye el desprendimiento por esfuerzos, gravedad o tiempo abierto, y no se ha contrastado con tajeos medidos.

## Pernos plegables en «Diseño de la labor» y dilución contrastada (versión 30)

**Pernos plegables.** Son una alternativa más de «Diseño de la labor», con la carga, el FS y el largo mínimo (zona suelta + 1 m) de los demás pernos.
Capacidad: la menor entre el acero en su punto más débil y la adherencia. Aparecen si el perno recto no entra, siempre, o nunca, según se elija.

- Los pernos rectos ya no se dan por buenos si no entran en la labor. El helicoidal se puede aceptar en tramos con cople.
- En labores de hasta 3 m de ancho la malla de todos los pernos no pasa de la mitad del largo ni de 1.5 m.
- Si la carga equivale a más roca que el ancho de la labor, se avisa: Barton no depende del ancho.
- No se diseñan plegables con σmax/σci mayor que 0.37.
- La herradura se limita a 1.3 veces el ancho; más alta, los hastiales se cruzaban.

**Dilución.** La pestaña compara el diseño con la atenuación de Kidd Creek (Liu y otros, 1998), con ELOS medidos en Dugald River y con el desprendimiento
por secuencia (Henning y Mitri, 2007) y por fallas (Suorineni y otros, 1999). Con los datos de Kidd Creek la fórmula da 0.55 m de rotura; el paper reporta unos 0.6 m.
Sigue sin calibrarse con tajeos propios.

## Cuñas con agua y esfuerzos in situ (versión 31)

«Diseño de la labor» y «Tajeo y labores (3D)» usan el mismo motor, `calculos/cunas.py`. En «Discontinuidades y fallas» la pestaña «Cuñas» queda solo para verlas.

| Qué | Cómo |
|---|---|
| Equilibrio | Peso y empuje del agua fijan el modo (Goodman y Shi). Sostenimiento pasivo, como en el manual teórico de Unwedge |
| Agua | Seca; drenada hacia la excavación (cero en la pared, crece como flujo radial, Goodman y otros, 1965); sin drenaje (toda la columna); o presión medida |
| Esfuerzos | Hueco elíptico elástico del tamaño de la excavación, deformación plana. Presión normal efectiva media en cada cara; la tracción cuenta como cero |
| Relajación | Bray (Crawford y Bray, 1983; Brady y Brown, 2004) con kn/ks = 10; Bandis y otros (1983) midieron de 7 a 37 con 0.25 MPa y de 5 a 16 con 1 MPa |
| Techo | Por defecto se sostiene todo lo que cuelga, sin contar el confinamiento |
| Shotcrete | Perímetro de la cuña: adherencia en 3 cm (5 cm si pasa de 1 MPa) o corte directo de 1, 2, 6 y 8 MPa a 8 h, 1 día, 7 y 28 días (Barrett y McCreath, 1995) |
| Cimbras, cuadros y arcos | Carga del macizo o cuña de techo, la mayor. En el ápice la cuña pesa el triple de su promedio por metro. No se verifican para cuñas de hastial: se avisa |

Comprobado contra Kirsch, el borde libre de carga, la clave de una elipse y la fórmula de Bray. Sin juntas, «Diseño de la labor» da lo mismo que la versión 30.
Criterios propios: tajeos con dos secciones (a través y a lo largo del rumbo) y la menor presión de las dos en las cajas. La voladura, el sismo, la cohesión y el tajeo vecino
entraron en la versión 32. σh es igual en todas las direcciones.

## Cohesión, voladura, sismo y tajeo vecino (versión 32)

Valen para «Diseño de la labor» y «Tajeo y labores (3D)». Todo empieza apagado o en cero, salvo el efecto del tajeo en sus labores.

| Qué | Cómo | Fuente |
|---|---|---|
| Cohesión | c por el área de cada cara detrás de la zona dañada. Solo caras en contacto; en caída libre, su parte cortante. Se escribe por familia y por falla; empieza en 0 | Equilibrio límite. Barton–Bandis para estimar φ y c |
| Voladura cercana | VPP = K·(D/√W)^−β, con K = 1725 y β = 1.6 | Yugo y Shin (2015) |
| Evento de la mina | VPP con magnitud y distancia, la misma ley de «Altos esfuerzos» | Libro |
| De VPP a fuerza | a = v²/(2·d·g): frenar la cuña lanzada a v dentro del desplazamiento tolerable d (10 mm) | Criterio propio de energía; Malmgren y Nordlund (2006) piden que el sostenimiento consuma esa energía |
| Sismo de la zona | PGA de superficie por 1, 0.9, 0.8 o 0.7 según la profundidad, como fuerza estática equivalente | Hashash y otros (2001), tabla 4 |
| FS con sacudida | 1.1 (inicial), sin confinamiento, en la dirección más desfavorable: hacia la excavación, hacia abajo o por donde desliza | Criterio propio |
| Tajeo vecino | El tajeo minado es una elipse elástica; sus esfuerzos en la labor son los esfuerzos lejanos de esta | Muskhelishvili. Contrastado con Zhang y Mitri (2008) |
| Zona rota | Martin con esos esfuerzos: alarga los pernos si crece por el tajeo | Libro |
| Cajas en tracción | A = 0.9·exp(11·σT/σci) en el N′ del tajeo | Diederichs y Kaiser (1999), ec. 30 |

- El tajeo vecino solo puede quitar confinamiento a una cuña, nunca sumarlo: se calcula con y sin él y queda el menor FS.
- Con 10 mm y FS estático 1.5 se tolera hasta unos 270 mm/s. Yugo y Shin (2015) midieron hasta 250 mm/s sin daño en pernos ni shotcrete.
- Contraste con Zhang y Mitri (2008), σ1 a la cota del cuarto tajeo: la app lo gira 43, 41 y 39° a 40, 50 y 60 m; el paper, 55, 50 y 45°. Con los seis tajeos, el esfuerzo máximo queda en 0.66 del
  inicial a 50 m; en el paper, 0.49. El paper usa roca que se rompe y la app es elástica: acierta la tendencia, no el valor.
- Con K alto (desde 1.2 a 1.5, según la forma) las cajas del tajeo salen en tracción y N′ puede bajar respecto a la versión 31.
- En tajeos sin ingreso, las cuñas más chicas que la malla de cables se cuentan como dilución y ya no impiden el diseño.

Límites: deformación plana (exagera el efecto de tajeos cortos), un solo tajeo, movimiento por disparo sin acumular, cimbras, cuadros y arcos solo con carga estática, y sin datos propios de vibración ni de esfuerzos.

## Frente ciego, VCR invertido y galería piloto (versión 33)

| Método | Qué se agregó |
|---|---|
| Taladros largos desde galerías | «Solo la inferior (frente ciego)»: realces hasta un techo ciego, slot ascendente y ciego en un solo disparo, una sola galería en planos, 3D, reporte y elementos finitos |
| VCR | «Solo la inferior (frente ciego)»: una carga esférica por rebanada en cada taladro, todas en un disparo. Informa rebanadas, relleno entre cargas, retardo mínimo y espacio libre en la galería |
| Cámaras y pilares, banqueo vertical | Galería piloto desde donde se perfora, revisión del carrusel, pilares, cámara ya banqueada y corte longitudinal. Si la galería es más angosta que la cámara: vertical donde cabe el equipo y abanico hacia los pilares |
| Cámaras y pilares, banqueo frontal | Galería piloto como cara libre, cámara donde trabaja el jumbo, pilares y corte longitudinal |

Criterios y fuentes:

- Aviso si un realce ciego pasa de 18.3 m: límite de uso en la mina Coleman (Townend y Sampson-Forsythe, 2014).
- Vacíos de la chimenea ciega: Rouse (2024). Con menos de 90 % del alivio de su línea media, la app avisa y dice cuántos vacíos poner.
- VCR invertido: Liu y otros (2018) citan 15 m en Elandsrand y un máximo de 29 m con taladros de 114 mm. La app avisa desde 15 m.
- Espacio libre: 1.3 veces el volumen menos el 20 % que puede quedar arriba (Liu y Tran, 2000). El talud de 0.7 veces el alto de la galería es un criterio propio.
- Esbeltez del pilar: NIOSH reporta que el banqueo bajó w/h de 1.73 a 0.92 en promedio, y que las 9 fallas de pilar tenían 1.5 o menos.

- Orden de salida con galería angosta: del centro hacia los pilares. En elementos finitos, empezar por la esquina arrancó 1 a 3 % del anillo; desde el centro y con 40 ms de cálculo, 77 a 85 %.

Límites: no hay un caso medido para calibrar el frente ciego. La secuencia ordena los taladros de una rebanada, no todas las rebanadas. No se diseña con solo la galería superior.
Con las dos galerías o la galería piloto de todo el ancho, las mallas son iguales a las de la versión 32.

## Slot ciego y VCR invertido con datos de mina (versión 34)

| Cambio | De dónde sale |
|---|---|
| Cuele «Malla blindada de Ernest Henry»: 7 vacíos y 4 cargados al tresbolillo, adaptado a tu sección y tus diámetros | Hawtin y otros (2021), figs. 5 y 7; Purvis y Liu (2017) |
| Tiempos por metro: 50 ms/m entre los cuatro primeros taladros de una chimenea ciega y 10 a 20 después; 22 ms/m en una pasante | Los mismos; Chandrakar y otros (2023) |
| Relación de vacío y confinamiento (longitud / área) con aviso; de 1 a 3 iniciadores por taladro | Chandrakar y otros (2023) |
| Sobreperforación de cargados y vacíos en chimeneas ciegas | Purvis y Liu (2017): 2 y 4 m en chimeneas de 22 a 30 m |
| VCR invertido: rebanadas de 1.0·D_o, 250 ms o más entre rebanadas, 50 ms dentro de cada una y tabla de tiempos por rebanada | Liu y otros (2018) |

Comprobado con lo publicado: los 15 tiempos del disparo de 25 m de Ernest Henry salen iguales, y la relación de vacío reproduce los extremos de los cueles de Chandrakar (7 % con vacíos de 115 mm a 4.8 diámetros; 34 % con los de 165 mm a 2.2).
Criterios propios: la malla se escala con el diámetro, la sobreperforación con la altura, y el aviso de pocos vacíos salta bajo 70 % de la referencia. Después de los cuatro primeros taladros, un cuele sin blindar usa 20 ms/m.
Límites: Chandrakar midió chimeneas pasantes; Liu rompió 32 m con salida por los dos extremos y su prueba con una sola cara libre se cerró a los 12 m. No se incluye el factor de éxito de Lovitt porque pide un factor de roca calibrado en cada mina.

## Agua, slot ancho y Producción unificada (versión 35)

| Cambio | De dónde sale |
|---|---|
| «Agua en los taladros» en todas las labores: cambia ANFO por un explosivo que resiste, recalcula la malla y la compara con la seca | Schettler y Brashear (1996); Thorpe (1994); Segura y otros (2026) |
| Carga combinada: emulsión en el tramo con agua y ANFO arriba, en taladros hacia abajo | Schettler y Brashear (1996). El margen de 0.5 m sobre el agua es criterio propio |
| Lo mismo en Superficie, dentro de «Taladro y explosivo», con energía, perforación y costo por m³ | Los mismos |
| Slot llevado hasta las cajas con abanicos cuando la veta es más ancha que la galería | Henning y otros (2001), Bousquet 2 |
| Cada anillo sale del centro hacia las cajas y el siguiente espera a que termine | Criterio propio, comprobado en elementos finitos |
| «Taladros largos (libro)» pasó a Producción: cuele Holmberg de cuatro secciones, retardos Exanel, LCOU y «Comprobar con el libro» | Libro de taladros largos |
| «Tajeo y labores» parte del tajeo diseñado en Producción | — |

Criterios propios: burden lateral del ensanche 0.8·B, 100 ms entre taladros y 25 ms entre abanicos, 0.5 m de emulsión sobre el agua.
La regla de Producción cambia los taladros y el factor de carga con el explosivo; no asegura la misma fragmentación. En Superficie la app avisa si la energía por m³ baja más de 15 %.
Límites: las pruebas con agua son en tubos de 150 mm y duraron una hora. No hay caso medido para calibrar el slot en abanico. Las horas de resistencia al agua y el diámetro crítico salen de la ficha técnica de cada producto.
