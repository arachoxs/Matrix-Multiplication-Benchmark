# Matrix Multiplication Benchmark: De Naive a Tiling

Este proyecto presenta un análisis comparativo de rendimiento entre distintas optimizaciones para la multiplicación de matrices en C++. El objetivo es demostrar cómo la **gestión de la memoria caché** y el **paralelismo** pueden reducir los tiempos de ejecución de minutos a segundos sin cambiar el hardware.

## Objetivos

- Analizar el impacto de los _cache misses_ en algoritmos de complejidad $O(n^3)$.
- Implementar y comparar técnicas de optimización: Transposición, Loop Swap y Tiling. \* Utilizar **OpenMP** para aprovechar el procesamiento multinúcleo.
- Validar la correctitud de los datos mediante pruebas de tolerancia.

---

# Algoritmo de Naive

Este es el algoritmo mas conocido por todos debido a su simplicidad para entenderlo y plasmarlo , aca un ejemplo del algoritmo:

```cpp
int naiveMultiplication(const vector<vector<double>> &A, const vector<vector<double>> &B, vector<vector<double>> &C, int N)
{
	for (int i = 0; i < N; i++)
	{
		for (int j = 0; j < N; j++)
		{
			double sum = 0.0; // Variable temporal para acumular la suma de productos
			for (int k = 0; k < N; k++)
			{
				sum += A[i][k] * B[k][j]; // A cambia entre la fila i y la columna k, B cambia entre la fila k y la columna j
			}
			C[i][j] = sum;
		}
	}
	return 0;
}
```

Como podemos notar a simple vista su complejidad computacional es de n³.
Ahora vamos a explorar distintas soluciones para hacer que el tiempo de ejecución de este algoritmo sea reducido.
Porque definir primero la variable suma , luego incrementar ahí y luego asignárselo al espacio de la matriz? en vez de hacer:

```cpp
c[i][j] += A[i][k]*B[k][j]
```

Esto es porque como sum es un registro temporal el tiempo para acceder a este es mucho menor.

# Localidad de datos (cache)

Para esta optimización, debemos entender cómo el sistema gestiona los **datos** en ejecución. La CPU tiene dos alternativas: la **memoria caché** y la **memoria RAM**. La caché de la CPU se divide en tres niveles (**L1, L2 y L3**), siendo la **L1** la más cercana al chip y la más rápida.
Normalmente, el sistema siempre intenta usar la caché primero, pero cuando el algoritmo accede a datos de forma desordenada (como ocurre en el triple bucle base), la caché se llena rápido y el procesador se ve obligado a buscar el resto de los **operandos** en la **RAM**. Ahí es donde se pierde el rendimiento, pues la RAM es mucho más lenta. El provecho real de esta optimización consiste en organizar el algoritmo para que los datos queden "atrapados" en la memoria caché el mayor tiempo posible, reduciendo drásticamente los tiempos de ejecución.

Como funciona esto? El problema radica en la definición del producto punto: fila de A por columna de B. En C++, al cargar un dato de la matriz A, el sistema carga toda su **línea de caché**; como recorremos la fila, aprovechamos todos los datos contiguos sin hacer saltos. Sin embargo, en la matriz B, al recorrer una columna, saltamos entre filas. Esto provoca que carguemos una línea de caché completa para usar solo un dato, desperdiciando el resto del bloque. Este proceso llena la caché rápidamente con datos que no se usan de inmediato, provocando que se 'expulsen' datos útiles y obligando al sistema a recurrir a la **memoria RAM**, que es mucho más lenta.
Tenemos dos alternativas para abarcar este probleama:

## Transposicion

En esta alternativa vamos a usar transposicion de matriz para que la columna de la matriz B se convierta en una fila continua, y finalmente se modifica el algoritmo inicial de naive , para que la matriz A y B esten accediendo ambos a la fila completa.
El algoritmo quedaria:

```cpp
int transpuestaMultiplication(const vector<vector<double>> &A, const vector<vector<double>> &BT, vector<vector<double>> &C, int N)
{
	for (int i = 0; i < N; i++)
	{
		for (int j = 0; j < N; j++)
		{
			double sum = 0.0; // Variable temporal para acumular la suma de productos
			for (int k = 0; k < N; k++)
			{
				sum += A[i][k] * BT[j][k]; // A cambia entre la fila i y la columna k, BT cambia entre la fila j y la columna k
			}
			C[i][j] = sum;
		}
	}
	return 0;
}
```

Es importante aclarar que para que el algoritmo se ejecute de manera correcta la matriz B debe ser Transpuesta.

## LoopSwap

Una alternativa mas eficiente a la transposicion es alternar los ordenes de los ciclos, de la siguiente forma:

```cpp
int loopSwapMultiplication(const vector<vector<double>> &A, const vector<vector<double>> &B, vector<vector<double>> &C, int N)
{
	for (int i = 0; i < N; i++)
	{
		for (int k = 0; k < N; k++)
		{
			double temp = A[i][k]; // Variable temporal para almacenar el valor de A[i][k]
			for (int j = 0; j < N; j++)
			{
				C[i][j] += temp * B[k][j]; // Acumular el producto en C[i][j]
			}
		}
	}
	return 0;
}
```

¿Cómo funciona esto realmente? Lo que hacemos es intercambiar el segundo bucle por el tercero (el más interno), pasando de un orden I-J-K a uno **I-K-J**. De esta forma, como podemos notar en el código, seguimos trayendo la fila completa de la memoria a la caché, pero la gran diferencia es que ahora, como la **j** es el bucle más interno, estamos usando esa **j** para recorrer por completo la fila de la matriz B de un solo golpe.

En la versión común, traíamos esa fila pero solo usábamos un dato y saltábamos a otra fila, desperdiciando el resto del espacio de la caché. Aquí, al poner la **j** adentro, exprimimos cada dato de la fila que acabamos de cargar antes de pasar a la siguiente.

Además, podemos notar que la asignación de la matriz **C** también cambia. Ya no vamos a asignar el valor final de cada celda de **C** de la forma común (haciendo todo el producto punto de una vez), sino que vamos a ir sumando los valores de cada campo de **C** de manera progresiva. Es como si estuviéramos construyendo la matriz final por "capas": tomamos un solo dato de la matriz A, lo multiplicamos por toda una fila de B y lo vamos acumulando en la fila de C. Esto es muy eficiente porque, aunque hacemos las mismas operaciones matemáticas, la CPU vuela porque siempre encuentra los datos uno junto al otro, eliminando los saltos y las esperas innecesarias a la memoria RAM.

# Paralelismo

Ahora en base al algoritmo usando LoopSwap vamos a agregar mas rendimiento usando aprovechamiento de hilos.
Para este paso vamos a usar OpenMP
esto lo que hace es por medio de una instruccion de la forma:

```cpp
#pragma omp <directive> [clause[,clause]...]
```

donde nuestras directivas seran parallel y for, nos va a dividir nuestro for loop mas exterior en subtareas que seran gestionadas cada una segun la cantidad de hilos que soporte nuestra cpu de forma automatica, es decir OpenMp detecta nuestro poder de procesamiento y gestiona la division de subtareas de forma automatica y de una manera mas sencilla para la prueba.

# instrucciones de ejecucion

Algo importa es que se debe compilar el archivo principal de la siguiente forma:

```cpp
g++ -O3 -fopenmp multiplicacion.cpp -o programa_base
```

- g++: es nuestro compilador el cual traducira nuestro programa.
- -03: hace unos ajustes especialez de optimizacion para que nuestro programa sea mas eficiente.
- -fopenmp: le dice a el compilador que no ignore los "comentarios" de #pragma
- murltiplicacion: es nuestro archivo origen.
- -o programa_base: es nuestro archivo de salida de compilacion , el ejecutable.
  Finalmente para ejecutar nuestro archivos en el directorio donde se guardo el programa base realizamos:

```
./programa_base
```

# Resultados

Para la comparacion todo se realizo dentro del mismo archivo main , y se analiza solo los tiempos de ejecucion de cada metodo por separado.
Se tiene funciones de ayuda como:

- llenarMatriz que permite llenar las matrices con una semilla generada apartir del tamaño que se indique de matriz.
- matrizTranspuesta: para transponer la matriz y probar el metodo de transposicion.
- reiniciarMatriz: Permite setear las matrices resultantes a ceros.
- MatricesIguales: permite comparar dos matrices y se le da un valor de tolerancia para cada comparacion.
- verificarTodas: Permite corroborar que todas las matrices son iguales a la base.
  Para probar los resultados se va a ejecutar 5 veces el programa con matrices de tamaño 2000 (este dato fue seleccionado debido a la capacidad de mi laptop y el tiempo de ejecucion) y se promediara para dar los veredictos finales.

### Tabla Comparativa de Rendimiento (Matriz 2000x2000)

| Ejecucion      | Algoritmo Base (s) | Con Transpuesta (s) | Loop Swap i-k-j (s) | Loop Swap Paralelo (s) |
| :------------- | :----------------: | :-----------------: | :-----------------: | :--------------------: |
| Prueba 1       |      13.1286       |       4.1991        |       2.9535        |         1.3291         |
| Prueba 2       |      15.1103       |       4.2269        |       3.8888        |         2.4448         |
| Prueba 3       |      15.4277       |       5.4429        |       3.1819        |         1.6427         |
| Prueba 4       |      15.3911       |       4.4811        |       3.1020        |         1.3893         |
| Prueba 5       |      15.4672       |       4.2945        |       2.9832        |         1.3648         |
| **PROMEDIO**   |    **14.9050**     |     **4.5289**      |     **3.2219**      |       **1.6341**       |
| **MEJORA (X)** |     **1.00x**      |      **3.29x**      |      **4.62x**      |       **9.12x**        |

En la tabla de resultados se puede apreciar la diferencia significativa entre el **Loop Swap Paralelo** y el **Algoritmo Base**, alcanzando una mejora de rendimiento de **9.12x**. En escenarios de computación de alto rendimiento, este factor de aceleración es crítico para la viabilidad de un sistema.

Finalmente, es necesario aclarar que el algoritmo ganador en esta comparativa no representa el límite teórico de eficiencia. Si el tamaño de la matriz escala significativamente, los datos excederían la capacidad de la **memoria caché L1/L2**, provocando una caída en el rendimiento debido a los fallos de caché (_cache misses_). Para mitigar este cuello de botella físico, la alternativa superior sería la implementación de **Tiling (o Blocking)**, que subdivide el problema en bloques que se ajustan perfectamente a la jerarquía de memoria del procesador.

como se sabe que este algoritmo fue el absoluto ganador solo se brinda una tabla para 4096 datos donde se expone la mejora de eficiencia de esta tecnica.

## Comparativa Final de Alto Rendimiento (Matriz 4096x4096)

| Algoritmo                 | Tiempo (s)  | Tiempo (min) | Mejora (Speedup) | Eficiencia de Memoria         |
| :------------------------ | :---------: | :----------: | :--------------: | :---------------------------- |
| **1. Algoritmo Base**     |  263.4690   |   4.39 min   |      1.00x       | Pobre (Cache Misses masivos)  |
| **2. Con Transpuesta**    |   40.6384   |   0.67 min   |      6.48x       | Media (Mejora lectura de B)   |
| **3. Loop Swap (i-k-j)**  |   31.5356   |   0.52 min   |      8.35x       | Alta (Acceso lineal contiguo) |
| **4. Loop Swap Paralelo** |   27.0785   |   0.45 min   |      9.73x       | Alta + Multinúcleo            |
| **5. Tiling (Bloque 32)** | **19.8528** | **0.33 min** |    **13.27x**    | **Óptima (Bloqueo en L1)**    |

---

# Fuentes

- https://michalpitr.substack.com/p/optimizing-matrix-multiplication
- https://www.reddit.com/r/C_Programming/comments/1iq9t0j/optimizing_matrix_multiplication/?tl=es-419
- https://www.geeksforgeeks.org/cpp/introduction-to-parallel-programming-with-openmp-in-cpp/
- https://coffeebeforearch.github.io/2020/06/23/mmul.html
