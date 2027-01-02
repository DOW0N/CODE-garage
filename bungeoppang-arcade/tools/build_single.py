"""index.html 에 3D 모델을 넣어 파일 하나로 만든다. 공유 링크에서 모델 파일을 따로 받지 못해도 3D 로 나온다.
사용법: python tools/build_single.py <나올 파일>"""
import base64, json, pathlib, sys

root = pathlib.Path(__file__).resolve().parent.parent
models = {f.stem: 'data:model/gltf-binary;base64,' + base64.b64encode(f.read_bytes()).decode() for f in sorted((root / 'assets/characters').glob('*.glb'))}
html, mark = (root / 'index.html').read_text('utf-8'), '<script src="https://cdnjs'
assert len(models) == 7 and html.count(mark) == 1
pathlib.Path(sys.argv[1]).write_text(html.replace(mark, f'<script>window.GLB = {json.dumps(models)}</script>\n{mark}'), 'utf-8')
