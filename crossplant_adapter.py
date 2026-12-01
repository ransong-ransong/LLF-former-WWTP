"""Seven-channel adapter used for independent retraining at the second plant."""
import ast
import inspect
import sys

import config
config.INPUTS = config.INPUTS[:7]
import full_innovation_models as M
import universal_backbone_adapters as U
import combined_linear_shortcut as L
import mamba_models as MB

INDEX = [3, 5, 6, 4]

def adapt(cls, module, **overrides):
    """Replace only literal channel count11; archive exact executed class source."""
    src=inspect.getsource(cls);tree=ast.parse(src);changes=[]
    class Channels(ast.NodeTransformer):
        def visit_Constant(self,node):
            if type(node.value) is int and node.value==11:
                changes.append(node.lineno);return ast.copy_location(ast.Constant(7),node)
            return node
    tree=Channels().visit(tree);ast.fix_missing_locations(tree)
    # Keep live module globals: Native sets E.LOOKBACK immediately before construction.
    # Copying this dictionary would freeze LOOKBACK at24 for longer-history models.
    ns=vars(module);ns.update(overrides)
    exec(compile(tree, inspect.getsourcefile(cls), "exec"), ns)
    return ns[cls.__name__]

def install_adaptations():
    # Constructors/forward boundaries only; vendor models and their equations unchanged.
    module=sys.modules[M.NativeJoint.__module__]
    M.NativeJoint=adapt(M.NativeJoint,module);M.E.JointModel=M.NativeJoint
    M.A.AdditionalJointModel=adapt(M.A.AdditionalJointModel,M.A)
    MB.OfficialForecast=adapt(MB.OfficialForecast,MB)
    U.PatchHeadInput=adapt(U.PatchHeadInput,U)
    U.UniversalForecast=adapt(U.UniversalForecast,U)
    L.UniversalForecast=U.UniversalForecast
    L.LinearShortcutForecast=adapt(L.LinearShortcutForecast,L)
    assert M.INDEX==INDEX and M.E.INDEX==INDEX

