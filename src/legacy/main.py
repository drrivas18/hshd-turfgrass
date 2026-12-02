from spectral import *
import spectral.io.envi as envi
import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from Biblioteca import*
import time
from scipy.signal import convolve

NameHSI1 = "NewImg/img1/m0002C.hdr"
NameHSI2 = "NewImg/img2/m0006C.hdr"
Director = "ImgOriginal/"

#NameGas = "m00"
#NameTin = "g00"
#NameOil = "d00"
#NameVir = "a00"
Exten = ".hdr"
ExtenOu = "C"

ListName = ["m00", "g00", "d00", "a00"]

for i in range(32):
    for j in ListName :
        if i < 28 and ListName != "m00":
            if i+1 < 10 :
                Zero = "0"
                Cadena = j + Zero + str(i+1)
            else :
                Cadena = j + str(i+1)
            # Abrir la imagen hiperespectral
            img1 = open_image(Director+Cadena+Exten)
            # Cortar Blanco
            img2 = CortarBlan(Director+Cadena+Exten,Cadena+ExtenOu,False)
            # Grafica dimencional
            GraphLineal(img2)
            # Calcular Error de region blanco
            ListaPromErr = CalculoErr(img2, False)
            # Cortar Cesped
            img4 = CortarHSI (Director+Cadena+Exten, Cadena+ExtenOu, False)
            #Aplicar offset al cesped
            Cubo3D = RepararImg(img4, True, ListaPromErr, Cadena+ExtenOu)


print("break")

#img1 = open_image(NameHSI1)
#img2 = open_image(NameHSI2)

#Offset = np.empty((img1.shape[0], img1.shape[1], img1.shape[2]), np.uint16)
#Off1 = np.empty((img1.shape[0], img1.shape[1], img1.shape[2]), np.uint16)
#Off2 = np.empty((img2.shape[0], img2.shape[1], img1.shape[2]), np.uint16)

#for L in range(img1.shape[2]):
#    Off1 = img1.read_bands([L])[:,:,0]
#    Off2 = img2.read_bands([L])[:,:,0]
#    #for Y in range(img1.shape[1]):
#    #    for X in range(img1.shape[0]):
#    Offset[:,:,L] = (Off1 - Off2)

#for L in range(len(Offset[0, 0, :])):
#    for Y in range(len(Offset[0, :, 0])):
#        for X in range(len(Offset[:, 0, 0])):
#            Offset[X][Y][L] = Offset[X][Y][L] >> 4
#GraphCajasBigote(Offset)


#for L in range(20):
    # Obtener las dimensiones de img1
#    img1_shape = img1.shape
#    img2_shape = img2.shape

    # Leer los datos de la banda actual
#    Cubo2D = img1.read_bands([L])  # Banda L de img1
#    Cubo2D2 = img2.read_bands([L])  # Banda L de img2

    # Convertir a entero sin signo de 16 bits
#    Cubo2D = Cubo2D.astype(np.uint16)
#    Cubo2D2 = Cubo2D2.astype(np.uint16)

    # Aplicar desplazamiento de 4 bits a la derecha
#    Cubo2D = Cubo2D >> 4
#    Cubo2D2 = Cubo2D2 >> 4

    # Aplanar a 1D
#    Cubo1D = Cubo2D.flatten()
#    Cubo1D1 = Cubo2D2.flatten()

    # Ordenar los vectores
#    Cubo1D[:] = np.sort(Cubo1D)
#    Cubo1D1[:] = np.sort(Cubo1D1)

    # Convertir a tipo con rango más amplio para evitar errores
#    Cubo1D = Cubo1D.astype(np.int64)
#    Cubo1D1 = Cubo1D1.astype(np.int64)

    # Calcular la convolución
#    convolucion = convolve(Cubo1D, Cubo1D1, mode='full')

    # Calcular la correlación
#    correlacion = np.correlate(Cubo1D, Cubo1D1, mode='full')

    # Calcular la correlación normalizada
#    numerador = np.correlate(Cubo1D, Cubo1D1, mode='full')
#    denominador = np.sqrt(np.sum(Cubo1D ** 2) * np.sum(Cubo1D1 ** 2))
#    correlacion_normalizada = numerador / denominador

    # Graficar los resultados
#    plt.figure(figsize=(15, 10))

    # Graficar los datos originales
#    plt.subplot(3, 1, 1)
#    plt.plot(Cubo1D, color='b', label='Datos Ordenados img1')
#    plt.plot(Cubo1D1, color='r', label='Datos Ordenados img2')
#    plt.title(f'Gráfica de Datos Ordenados (Banda {L})')
#    plt.xlabel('Índice')
#    plt.ylabel('Valor')
#    plt.legend()
#    plt.grid(True)

    # Graficar la convolución
#    print(convolucion)
#    plt.subplot(3, 1, 2)
#    plt.plot(convolucion, color='g', label='Convolución')
#    plt.title(f'Convolución de img1 e img2 (Banda {L})')
#    plt.xlabel('Índice')
#    plt.ylabel('Valor')
#    plt.legend()
#    plt.grid(True)

    # Graficar la correlación
#    print(correlacion_normalizada)
#    plt.subplot(3, 1, 3)
#    plt.plot(correlacion_normalizada, color='m', label='Correlación')
#    plt.title(f'Correlación de img1 e img2 (Banda {L})')
#    plt.xlabel('Índice')
#    plt.ylabel('Valor')
#    plt.legend()
#    plt.grid(True)

    # Mostrar todas las gráficas
#    plt.tight_layout()
#    plt.show()