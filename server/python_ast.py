"""Inspect Python source via ast only. Never import or execute the supplied module."""
import ast
import json
import re
import sys

MAX_OPERATIONS = 160
CONTROL_TYPES = (ast.If, ast.Try, ast.With, ast.AsyncWith) + ((ast.Match,) if hasattr(ast, 'Match') else ())
METHODS = {'forward', 'predict', 'full_sort_predict', 'calculate_loss', 'propagate', 'message', 'aggregate', 'encode', 'decode', 'get_embedding', 'get_ego_embeddings', 'computer', 'compute'}


def main():
    source = sys.stdin.read(120 * 1024 + 1)
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as error:
        line = getattr(error, 'lineno', None)
        print(json.dumps({'error': f'Could not parse Python syntax{f" (L{line})" if line else ""}: {getattr(error, "msg", str(error))}'}, ensure_ascii=False))
        return
    classes = []
    methods = []
    symbols = []
    operations = []
    warnings = []
    module_kinds = {}
    module_instances = {}
    local_methods = {}
    for declaration in tree.body:
        if isinstance(declaration, ast.ClassDef):
            for method in declaration.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    local_methods[f'{declaration.name}.{method.name}'] = method

    def text(node, maximum=900):
        value = ast.get_source_segment(source, node) or ast.unparse(node)
        return value if len(value) <= maximum else value[:maximum] + ' …'

    def qualified(node):
        try:
            return ast.unparse(node)
        except (ValueError, RecursionError):
            return ''

    def call_key(node):
        return f'{node.lineno}:{node.col_offset}:{node.end_lineno}:{node.end_col_offset}'

    def nested_calls(node):
        return [call_key(item) for item in ast.walk(node) if isinstance(item, ast.Call)]

    def kind_for(expression):
        # Match callable names, not tensor variable names such as all_embeddings.
        # This is a structural hint, not semantic evaluation of a call.
        value = expression.lower()
        def calls(pattern):
            return bool(re.search(r'(?:' + pattern + r')\s*\(', value))
        if calls(r'sparse\.mm|spmm|\.propagate|message_passing|graph_?conv|\bgcn'):
            return 'propagation'
        if calls(r'normalize|layernorm|batchnorm|\bnorm'):
            return 'normalization'
        if calls(r'sigmoid|relu|tanh|gelu|leaky_relu|softmax'):
            return 'activation'
        if calls(r'\.mean|\.sum|torch\.mean|torch\.sum|stack|scatter|aggregate'):
            return 'aggregation'
        if calls(r'torch\.cat|torch\.concat|concatenate'):
            return 'fusion'
        if calls(r'\bembedding|parameterdict|get_ego_embeddings') or re.search(r'self\.\w*embedding\w*(?:\.weight|\[)', value):
            return 'embedding'
        if calls(r'linear|dense|matmul|\.mm') or '@' in value:
            return 'linear'
        if calls(r'score|rating|similarity|dot'):
            return 'scoring'
        return 'operation'

    class Declarations(ast.NodeVisitor):
        def __init__(self):
            self.class_name = ''

        def visit_ClassDef(self, node):
            classes.append({'name': node.name, 'line': node.lineno, 'bases': [qualified(base) for base in node.bases]})
            previous = self.class_name
            self.class_name = node.name
            self.generic_visit(node)
            self.class_name = previous

        def visit_FunctionDef(self, node):
            methods.append({'name': f'{self.class_name}.{node.name}' if self.class_name else node.name,
                            'line': node.lineno, 'endLine': node.end_lineno})
            self.generic_visit(node)

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Assign(self, node):
            expression = text(node.value)
            for target in node.targets:
                if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == 'self':
                    kind = 'module' if isinstance(node.value, ast.Call) else 'operation'
                    if any(value in expression.lower() for value in ['parameter', 'torch.rand', 'torch.zeros', 'torch.ones']):
                        kind = 'parameter'
                    symbols.append({'name': qualified(target), 'expression': expression, 'line': node.lineno, 'kind': kind})
                    module_kinds[f'{self.class_name}.{qualified(target)}'] = kind_for(expression)
                    if isinstance(node.value, ast.Call):
                        module_instances[f'{self.class_name}.{qualified(target)}'] = qualified(node.value.func)
            self.generic_visit(node)

    Declarations().visit(tree)

    class Flow:
        def __init__(self, scope):
            self.scope = scope
            self.producers = {}
            self.versions = {}
            self.iteration = 0

        def token(self, name):
            # Names are scoped to each method and rebound values receive a new version.
            return self.producers.get(name, f'{self.scope}::{name}@external')

        def names(self, node):
            found = []
            for item in ast.walk(node):
                if isinstance(item, ast.Attribute) and isinstance(item.ctx, ast.Load):
                    value = qualified(item)
                elif isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load) and item.id not in {'self', 'torch', 'F', 'nn', 'range', 'len', 'zip', 'enumerate', 'None', 'True', 'False'}:
                    value = item.id
                else:
                    continue
                token = self.token(value)
                if token not in found:
                    found.append(token)
            return found

        def target_names(self, node):
            if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
                return [qualified(node)]
            if isinstance(node, (ast.Tuple, ast.List)):
                return [name for item in node.elts for name in self.target_names(item)]
            return []

        def block_writes(self, node):
            names = []
            for child in ast.walk(node):
                if isinstance(child, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                    for target in targets:
                        for name in self.target_names(target):
                            if name not in names:
                                names.append(name)
                elif isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr in {'append', 'extend', 'add', 'update'}:
                    name = qualified(child.func.value)
                    if name not in names:
                        names.append(name)
            return names

        def add(self, node, expression, label, kind='operation', targets=None, reads=None):
            if len(operations) >= MAX_OPERATIONS:
                return
            reads_node = reads if reads is not None else node
            inputs = self.names(reads_node)
            calls = []
            callables = []
            for call in (item for item in ast.walk(reads_node) if isinstance(item, ast.Call)):
                name = qualified(call.func)
                callables.append(name)
                owner = self.scope.split('.')[0]
                target = None
                if re.fullmatch(r'self\.\w+', name):
                    direct = f'{owner}.{name[5:]}'
                    instance = module_instances.get(f'{owner}.{name}')
                    if direct in local_methods:
                        target = direct
                    elif instance and f'{instance}.forward' in local_methods:
                        target = f'{instance}.forward'
                if target is None or target.split('.')[-1] not in METHODS:
                    continue
                method = local_methods[target]
                params = [arg.arg for arg in list(method.args.posonlyargs) + list(method.args.args) if arg.arg != 'self']
                bindings = []
                for index, argument in enumerate(call.args):
                    if index < len(params) and not isinstance(argument, ast.Starred):
                        bindings.append({'parameter': params[index], 'expression': text(argument), 'inputs': self.names(argument), 'calls': nested_calls(argument)})
                for argument in call.keywords:
                    if argument.arg:
                        bindings.append({'parameter': argument.arg, 'expression': text(argument.value), 'inputs': self.names(argument.value), 'calls': nested_calls(argument.value)})
                calls.append({'key': call_key(call), 'target': target, 'expression': text(call), 'line': call.lineno, 'endLine': call.end_lineno,
                              'arguments': bindings, 'conditional': isinstance(node, CONTROL_TYPES) or any(isinstance(item, ast.IfExp) for item in ast.walk(reads_node))})
            names = targets or []
            self.iteration += 1
            output = None
            if names:
                # One operation may bind a tuple: map every name to the same source token.
                base = names[0]
                self.versions[base] = self.versions.get(base, 0) + 1
                output = f'{self.scope}::{base}@{self.versions[base]}'
                for name in names:
                    self.producers[name] = output
            operation = {'id': f'{self.scope}:{self.iteration}', 'label': label[:80], 'expression': expression,
                         'line': node.lineno, 'endLine': node.end_lineno or node.lineno,
                         'kind': kind, 'inputs': inputs, 'output': output, 'writes': names,
                         'calls': calls, 'callables': list(dict.fromkeys(callables))}
            if isinstance(node, ast.Return):
                values = node.value.elts if isinstance(node.value, (ast.Tuple, ast.List)) else [node.value]
                operation['returns'] = [text(value) if value is not None else 'None' for value in values]
            elif isinstance(node, CONTROL_TYPES) or isinstance(node, (ast.For, ast.While)):
                operation['returnSites'] = []
                for result in (item for item in ast.walk(node) if isinstance(item, ast.Return)):
                    values = result.value.elts if isinstance(result.value, (ast.Tuple, ast.List)) else [result.value]
                    operation['returnSites'].append({'expression': text(result), 'values': [text(value) if value is not None else 'None' for value in values],
                                                     'line': result.lineno, 'endLine': result.end_lineno})
            operations.append(operation)

        def statements(self, body):
            for node in body:
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    value = node.value
                    if value is None:
                        continue
                    targets = [target for t in (node.targets if isinstance(node, ast.Assign) else [node.target]) for target in self.target_names(t)]
                    expression = text(node)
                    kind = kind_for(text(value))
                    if isinstance(value, ast.Call):
                        call = qualified(value.func)
                        kind = module_kinds.get(f'{self.scope.split(".")[0]}.{call}', kind)
                    if kind == 'linear' and any(re.search(r'(?:score|rating|similarity)', target.lower()) for target in targets):
                        kind = 'scoring'
                    self.add(node, expression, ', '.join(targets) or 'Assignment', kind, targets, value)
                elif isinstance(node, ast.AugAssign):
                    targets = self.target_names(node.target)
                    # The previous version is an input to in-place updates.
                    reads = self.names(node.value) + [self.token(target) for target in targets]
                    self.add(node, text(node), f'{qualified(node.target)} update', kind_for(text(node)), targets, node.value)
                    if operations:
                        operations[-1]['inputs'] = list(dict.fromkeys(reads))
                elif isinstance(node, ast.Return):
                    self.add(node, text(node), 'Return', 'output', reads=node.value or node)
                elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                    # Keep the whole loop as a structural block. It is not a single executed layer.
                    targets = self.block_writes(node)
                    self.add(node, text(node), 'Loop · ' + text(node).splitlines()[0], 'propagation' if any(kind_for(text(child)) == 'propagation' for child in ast.walk(node) if isinstance(child, ast.Call)) else 'operation', targets)
                    if targets and operations:
                        output = operations[-1]['output']
                        for target in targets:
                            self.producers[target] = output
                    warnings.append(f'The loop at L{node.lineno} is a structural block that has not been unrolled. Iteration counts and intermediate loop values are not shown.')
                elif isinstance(node, CONTROL_TYPES):
                    targets = self.block_writes(node)
                    self.add(node, text(node), 'Control block · ' + text(node).splitlines()[0], 'operation', targets)
                    warnings.append(f'The control statement at L{node.lineno} is a source structure block. Its runtime execution path is not resolved.')
                elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                    call = qualified(node.value.func)
                    # List mutations have a true dependency on the previous list state.
                    targets = [qualified(node.value.func.value)] if isinstance(node.value.func, ast.Attribute) and node.value.func.attr in {'append', 'extend', 'add', 'update'} else []
                    self.add(node, text(node), call, kind_for(text(node)), targets, node.value)

        def function(self, node):
            args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
            if node.args.vararg:
                args.append(node.args.vararg)
            if node.args.kwarg:
                args.append(node.args.kwarg)
            for argument in args:
                if argument.arg == 'self':
                    continue
                self.add(node, f'{argument.arg}: method input', argument.arg, 'input', [argument.arg], argument)
            self.statements(node.body)

    class Flows(ast.NodeVisitor):
        def __init__(self):
            self.class_name = 'module'

        def visit_ClassDef(self, node):
            previous = self.class_name
            self.class_name = node.name
            for child in node.body:
                self.visit(child)
            self.class_name = previous

        def visit_FunctionDef(self, node):
            if node.name in METHODS:
                Flow(f'{self.class_name}.{node.name}').function(node)
            # Nested helpers are intentionally not traversed as separate forward passes.

        visit_AsyncFunctionDef = visit_FunctionDef

    Flows().visit(tree)
    if len(operations) >= MAX_OPERATIONS:
        warnings.append(f'Static analysis extracts at most {MAX_OPERATIONS} operations.')
    if not operations:
        warnings.append('No supported forward/predict method was found. Component declarations are shown instead.')
    if any(isinstance(node, ast.Call) and qualified(node.func) in {'eval', 'exec', 'getattr', 'setattr'} for node in ast.walk(tree)):
        warnings.append('Dynamic Python calls were found. Dynamically generated model structure is not resolved.')
    print(json.dumps({'version': 3, 'classes': classes, 'methods': methods, 'symbols': symbols,
                      'forwardOperations': operations, 'warnings': list(dict.fromkeys(warnings))}, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except (RecursionError, MemoryError):
        print(json.dumps({'error': 'The Python structure exceeds the safe complexity limit for static analysis.'}, ensure_ascii=False))
