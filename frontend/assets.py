"""Verify npm tarballs, copy only browser builds and notices."""

import base64, hashlib, io, tarfile, urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "vendor"
OUT.mkdir(exist_ok=True)
for pkg, version, filename, sha in [
    (
        "vue",
        "3.5.22",
        "vue.global.prod.js",
        "toaZjQ3a/G/mYaLSbV+QsQhIdMo9x5rrqIpYRObsJ6T/J+RyCSFwN2LHNVH9v8uIcljDNa3QzPVdv3Y6b9hAJQ==",
    ),
    (
        "echarts",
        "5.6.0",
        "echarts.min.js",
        "oTbVTsXfKuEhxftHqL5xprgLoc0k7uScAwtryCgWF6hPYFLRwOUHiFmHGCBKP5NPFNkDVopOieyUqYGH8Fa3kA==",
    ),
    (
        "swagger-ui-dist",
        "5.29.5",
        "swagger-ui-bundle.js",
        "2zFnjONgLXlz8gLToRKvXHKJdqXF6UGgCmv65i8T6i/UrjDNyV1fIQ7FauZA40SaivlGKEvW2tw9XDyDhfcXqQ==",
    ),
]:
    with urllib.request.urlopen(
        f"https://registry.npmjs.org/{pkg}/-/{pkg}-{version}.tgz", timeout=120
    ) as r:
        raw = r.read()
    if hashlib.sha512(raw).digest() != base64.b64decode(sha):
        raise ValueError(pkg)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        files = {"LICENSE": pkg + "-LICENSE", "NOTICE": pkg + "-NOTICE"}
        if pkg == "swagger-ui-dist":
            files.update({filename: "swagger.js", "swagger-ui.css": "swagger.css"})
        else:
            files["dist/" + filename] = pkg + ".js"
        for name, local in files.items():
            member = "package/" + name
            if member in tar.getnames():
                (OUT / local).write_bytes(tar.extractfile(member).read())
            elif name != "NOTICE":
                raise ValueError(member)
    print(pkg, version)
