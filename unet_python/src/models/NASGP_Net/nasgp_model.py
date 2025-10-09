import torch
import os
from deap import tools
from deap import creator, base
import deap.gp as gp
from .lib import gp_restrict
from .lib import gp_tree
from .lib.strongGPDataType import (moduleTorch, moduleTorchL, moduleTorchSe, moduleTorchCn, moduleTorchCt, moduleTorchP,
                              outChConv, outChSConv, kernelSizeConv, dilationRate,
                              tetha,wArithm)
from .lib.operators.functionSet import (convolution, sep_convolution,
                             res_connection, dense_connection,
                             se,
                             add, sub, cat,
                             maxpool, avgpool)
from .lib.toolbox_functions import (make_model)

def _build_pset():
  #%%Pset
  pset = gp_tree.PrimitiveSetTyped("main", [moduleTorch], moduleTorchP)


  #Pooling
  pset.addPrimitive(maxpool, [moduleTorchL], 
                    moduleTorchP, name='mpool')
  pset.addPrimitive(avgpool, [moduleTorchL], 
                    moduleTorchP, name='apool')

  pset.addPrimitive(maxpool, [moduleTorchCn], 
                    moduleTorchP, name='mpool')
  pset.addPrimitive(avgpool, [moduleTorchCn], 
                    moduleTorchP, name='apool')

  pset.addPrimitive(maxpool, [moduleTorchSe], 
                    moduleTorchP, name='mpool')
  pset.addPrimitive(avgpool, [moduleTorchSe], 
                    moduleTorchP, name='apool')

  pset.addPrimitive(maxpool, [moduleTorchCt], 
                    moduleTorchP, name='mpool')
  pset.addPrimitive(avgpool, [moduleTorchCt], 
                    moduleTorchP, name='apool')


  #Feature Construction Layer Optional
  #L,L; L,Cn; Cn,L; Cn,Cn; 
  pset.addPrimitive(add, [moduleTorchL, wArithm, moduleTorchL, wArithm], 
                    moduleTorchCt, name='add')
  pset.addPrimitive(sub, [moduleTorchL, wArithm, moduleTorchL, wArithm], 
                    moduleTorchCt, name='sub')
  pset.addPrimitive(cat, [moduleTorchL, moduleTorchL], 
                    moduleTorchCt, name='cat')

  pset.addPrimitive(add, [moduleTorchL, wArithm, moduleTorchCn,  wArithm], 
                    moduleTorchCt, name='add')
  pset.addPrimitive(sub, [moduleTorchL, wArithm, moduleTorchCn,  wArithm], 
                    moduleTorchCt, name='sub')
  pset.addPrimitive(cat, [moduleTorchL, moduleTorchCn], 
                    moduleTorchCt, name='cat')

  pset.addPrimitive(add, [moduleTorchCn, wArithm, moduleTorchL,  wArithm], 
                    moduleTorchCt, name='add')
  pset.addPrimitive(sub, [moduleTorchCn, wArithm, moduleTorchL,  wArithm], 
                    moduleTorchCt, name='sub')
  pset.addPrimitive(cat, [moduleTorchCn, moduleTorchL], 
                    moduleTorchCt, name='cat')

  pset.addPrimitive(add, [moduleTorchCn, wArithm, moduleTorchCn, wArithm], 
                    moduleTorchCt, name='add')
  pset.addPrimitive(sub, [moduleTorchCn, wArithm, moduleTorchCn, wArithm], 
                    moduleTorchCt, name='sub')
  pset.addPrimitive(cat, [moduleTorchCn, moduleTorchCn], 
                    moduleTorchCt, name='cat')

  # Se,Se; Se,L; L,Se;
  pset.addPrimitive(add, [moduleTorchSe, wArithm, moduleTorchSe, wArithm], 
                    moduleTorchCt, name='add')
  pset.addPrimitive(sub, [moduleTorchSe, wArithm, moduleTorchSe, wArithm], 
                    moduleTorchCt, name='sub')
  pset.addPrimitive(cat, [moduleTorchSe, moduleTorchSe], 
                    moduleTorchCt, name='cat')

  pset.addPrimitive(add, [moduleTorchSe, wArithm, moduleTorchL,  wArithm], 
                    moduleTorchCt, name='add')
  pset.addPrimitive(sub, [moduleTorchSe, wArithm, moduleTorchL,  wArithm], 
                    moduleTorchCt, name='sub')
  pset.addPrimitive(cat, [moduleTorchSe, moduleTorchL], 
                    moduleTorchCt, name='cat')

  pset.addPrimitive(add, [moduleTorchL, wArithm, moduleTorchSe,  wArithm], 
                    moduleTorchCt, name='add')
  pset.addPrimitive(sub, [moduleTorchL, wArithm, moduleTorchSe,  wArithm], 
                    moduleTorchCt, name='sub')
  pset.addPrimitive(cat, [moduleTorchL, moduleTorchSe], 
                    moduleTorchCt, name='cat')

  #Cn,Se; Se,Cn;
  pset.addPrimitive(add, [moduleTorchCn, wArithm, moduleTorchSe, wArithm], 
                    moduleTorchCt, name='add')
  pset.addPrimitive(sub, [moduleTorchCn, wArithm, moduleTorchSe, wArithm], 
                    moduleTorchCt, name='sub')
  pset.addPrimitive(cat, [moduleTorchCn, moduleTorchSe], 
                    moduleTorchCt, name='cat')

  pset.addPrimitive(add, [moduleTorchSe, wArithm, moduleTorchCn,  wArithm], 
                    moduleTorchCt, name='add')
  pset.addPrimitive(sub, [moduleTorchSe, wArithm, moduleTorchCn,  wArithm], 
                    moduleTorchCt, name='sub')
  pset.addPrimitive(cat, [moduleTorchSe, moduleTorchCn], 
                    moduleTorchCt, name='cat')

  # Recalibarion Layer Optional: Squeeze and Excitation Operation
  pset.addPrimitive(se, [moduleTorchL],
                    moduleTorchSe, name='se')
  pset.addPrimitive(se, [moduleTorchCn],
                    moduleTorchSe, name='se')

  #Feature Connection Layer Optional
  pset.addPrimitive(dense_connection, [moduleTorchL, tetha],#, kernelSizeConv, kernelSizeConv
                    moduleTorchCn, name='dCon')
  pset.addPrimitive(res_connection, [moduleTorchL],
                    moduleTorchCn, name='rCon')
    
  #Feature Extraction Layer
  pset.addPrimitive(convolution, [moduleTorch, outChConv, kernelSizeConv, kernelSizeConv, dilationRate],
                    moduleTorch, name='conv')
  pset.addPrimitive(sep_convolution, [moduleTorch, outChSConv, kernelSizeConv, kernelSizeConv, dilationRate],
                    moduleTorch, name='sconv')

  pset.addPrimitive(convolution, [moduleTorch, outChConv, kernelSizeConv, kernelSizeConv, dilationRate],
                    moduleTorchL, name='conv')
  pset.addPrimitive(sep_convolution, [moduleTorch, outChSConv, kernelSizeConv, kernelSizeConv, dilationRate],
                    moduleTorchL, name='sconv')

  #Terminals
  pset.addEphemeralConstant('outChConv', lambda:outChConv() , outChConv)
  pset.addEphemeralConstant('outChSConv', lambda:outChSConv() , outChSConv)
  pset.addEphemeralConstant('ksConv', lambda:kernelSizeConv() , kernelSizeConv)
  pset.addEphemeralConstant('dilationR', lambda:dilationRate() , dilationRate)
  pset.addEphemeralConstant('tetha', lambda:tetha(), tetha)
  pset.addEphemeralConstant('w', lambda:wArithm() , wArithm)

  pset.context.update({
      'outChConv':   (lambda: outChConv()),
      'outChSConv':  (lambda: outChSConv()),
      'ksConv':      (lambda: kernelSizeConv()),
      'dilationR':   (lambda: dilationRate()),
      'tetha':       (lambda: tetha()),
      'w':           (lambda: wArithm()),
  })

  pset.renameArguments(ARG0="mod")
  return pset

DEFAULT_STRING = (
    "apool("
      "sub("
        "rCon("
          "sconv("
            "conv(mod, C16, K5, K5, D1), "
            "SC16, K3, K3, D2"
          ")"
        "), "
        "W076, "
        "sconv("
          "conv(mod, C16, K3, K5, D1), "
          "SC16, K3, K3, D2"
        "), "
        "W074"
      ")"
    ")"
)

gp.__dict__.update({
    'C16': 16,    # outChConv
    'SC16': 16,   # outChSConv
    'K5': 5,      # kernelSizeConv
    'K3': 3,
    'D1': 1,      # dilationRate
    'D2': 2,
    'W076': 0.76, # wArithm
    'W074': 0.74,
})

def build_model(in_ch: int = 1, out_ch: int = 2, string: str | None = None):
    """
    Reconstruye el PSet y el individuo desde `string`, y devuelve el modelo PyTorch.
    """
    if string is None:
        string = DEFAULT_STRING
    # Evita recrear clases de creator si ya existen
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

    pset = _build_pset()
    pt = gp.PrimitiveTree.from_string(string, pset)
    ind = creator.Individual(pt)
    model = make_model(ind, in_ch, out_ch, pset)
    return model

def load_weights(model: torch.nn.Module, weights_path: str, strict: bool = True, map_location="cpu"):
    """
    Carga un state_dict (.pt) en el modelo.
    """
    sd = torch.load(weights_path, map_location=map_location)
    model.load_state_dict(sd, strict=strict)
    return model


def save_weights(model: torch.nn.Module, save_path: str):
    """
    Guarda solo los pesos (state_dict) en .pt
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)



