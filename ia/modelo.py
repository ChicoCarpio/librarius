"""Reconocedor de líneas de Librarius Phone: CNN + BiLSTM + CTC (CRNN), ~2,6 M de parámetros.

Entrada: (B, 1, 32, W) en escala de grises 0..1 (1 = papel). Salida: (B, T, N_CLASES) con T = W // 4, logits por paso.
La CNN baja el alto de 32 a 1 y el ancho a W/4; las dos capas BiLSTM leen la secuencia de izquierda a derecha y al revés.
Los pesos se entrenan desde cero (sin modelos de terceros).
"""
import torch
import torch.nn as nn

from alfabeto import N_CLASES


def bloque(entrada, salida):
    return [nn.Conv2d(entrada, salida, 3, padding=1, bias=False), nn.BatchNorm2d(salida), nn.ReLU(inplace=True)]


class Librarius(nn.Module):
    alto = 32                                   # alto de entrada de los recortes

    def __init__(self, ocultas=192, n_clases=N_CLASES):
        super().__init__()
        self.cnn = nn.Sequential(
            *bloque(1, 32), nn.MaxPool2d(2, 2),                         # 16 × W/2
            *bloque(32, 64), nn.MaxPool2d(2, 2),                        # 8 × W/4
            *bloque(64, 128), *bloque(128, 128), nn.MaxPool2d((2, 1)),  # 4 × W/4
            *bloque(128, 192), *bloque(192, 192), nn.MaxPool2d((2, 1)),  # 2 × W/4
            nn.Conv2d(192, 256, (2, 1), bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),  # 1 × W/4
            nn.Dropout2d(0.1),
        )
        self.lstm = nn.LSTM(256, ocultas, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.salida = nn.Linear(2 * ocultas, n_clases)

    def forward(self, x):
        x = self.cnn(x)                    # B, 256, 1, T
        x = x.squeeze(2).permute(0, 2, 1)  # B, T, 256
        x, _ = self.lstm(x)
        return self.salida(x)              # B, T, N_CLASES


CONFIG_PHONE = {'canales': (24, 48, 96, 96, 144, 144), 'final': 192, 'ocultas': 160}
# Red mediana: la misma forma que Phone (24 px, una BiLSTM) con los canales de la red grande E3 y más unidades ocultas.
CONFIG_MEDIA = {'canales': (32, 64, 128, 128, 192, 192), 'final': 256, 'ocultas': 224}


class LibrariusPhone(nn.Module):
    """Librarius Phone (E4): la misma idea con ~2,5 veces menos cálculo para el celular. Entrada (B, 1, 24, W); salida (B, T, N_CLASES) con T = W // 4.
    Alto de 24 px (en vez de 32), la mitad o menos de canales en la CNN y UNA sola capa BiLSTM.
    EO1: `alto` puede ser 32 o 48 (múltiplo de 8): la CNN deja alto/8 filas antes de la convolución final, que las junta (kernel (alto/8, 1))."""
    alto = 24

    def __init__(self, n_clases=N_CLASES, canales=CONFIG_PHONE['canales'], final=CONFIG_PHONE['final'], ocultas=CONFIG_PHONE['ocultas'], alto=24):
        super().__init__()
        assert alto % 8 == 0, 'el alto tiene que ser múltiplo de 8'
        self.alto = alto
        c0, c1, c2, c3, c4, c5 = canales
        self.cnn = nn.Sequential(
            *bloque(1, c0), nn.MaxPool2d(2, 2),                          # 12 × W/2
            *bloque(c0, c1), nn.MaxPool2d(2, 2),                         # 6 × W/4
            *bloque(c1, c2), *bloque(c2, c3), nn.MaxPool2d((2, 1)),      # 3 × W/4
            *bloque(c3, c4), *bloque(c4, c5),
            nn.Conv2d(c5, final, (alto // 8, 1), bias=False), nn.BatchNorm2d(final), nn.ReLU(inplace=True),   # 1 × W/4
            nn.Dropout2d(0.1),
        )
        self.lstm = nn.LSTM(final, ocultas, num_layers=1, bidirectional=True, batch_first=True)
        self.caida = nn.Dropout(0.1)
        self.salida = nn.Linear(2 * ocultas, n_clases)

    def forward(self, x):
        x = self.cnn(x).squeeze(2).permute(0, 2, 1)
        x, _ = self.lstm(x)
        return self.salida(self.caida(x))


def crear_modelo(arquitectura='base', n_clases=N_CLASES, alto=24):
    if arquitectura == 'media': return LibrariusPhone(n_clases=n_clases, alto=alto, **CONFIG_MEDIA)
    return LibrariusPhone(n_clases=n_clases, alto=alto) if arquitectura == 'phone' else Librarius(n_clases=n_clases)


def cargar_modelo(ruta, dispositivo='cpu'):
    """Librarius de un punto de control de cualquier experimento: deduce cuántas clases tiene (E1: 174; E2: más) de sus pesos.
    Devuelve (modelo, punto). Las letras de E1 son las primeras de alfabeto.ALFABETO, así que decodificar con el alfabeto actual sirve."""
    import torch
    punto = torch.load(ruta, map_location='cpu')
    n_clases = punto['modelo']['salida.weight'].shape[0]
    ocultas = punto['modelo']['salida.weight'].shape[1] // 2
    if punto.get('arquitectura') == 'media':
        modelo = LibrariusPhone(n_clases=n_clases, alto=punto.get('alto', 24), **CONFIG_MEDIA)
    elif punto.get('arquitectura') == 'phone':
        modelo = LibrariusPhone(n_clases=n_clases, alto=punto.get('alto', 24))
    else:
        modelo = Librarius(ocultas=ocultas, n_clases=n_clases)
    modelo.load_state_dict(punto['modelo'])
    return modelo.to(dispositivo).eval(), punto


def parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


if __name__ == '__main__':
    for m in (Librarius(), LibrariusPhone()):
        print(f'{type(m).__name__}: {parametros(m):,} parámetros, alto {m.alto}', tuple(m(torch.zeros(2, 1, m.alto, 256)).shape))
