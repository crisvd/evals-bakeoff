"""Generates the synthetic Spanish support-ticket dataset used by the bake-off (deterministic: fixed seed).

    python tools/make_dataset.py           # rewrite data/*.csv
    python tools/make_dataset.py --check   # exit 1 if the committed files differ

Design (so the comparison is not rigged in favour of any system):
  * three template families per intent:
      kw       - uses the vocabulary a keyword system expects ("reembolso", "abogado"...)
      para     - says the same thing in other words (paraphrase, no obvious keyword)
      novel    - phrasings that appear ONLY in the test set (generalisation to unseen wording)
  * train = kw + para; test = kw + para + novel, with different random slots, and no text appears in both
  * a noise pass (no accents, typos, ALL CAPS, lower-case) is applied to ~20% of the rows drawn and recorded in `noisy`. Exact
    repeats are then discarded, and clean rows repeat more often, so the final share is higher (24% of train, 34% of test)
  * `template` names the sentence each row was made from: rows of one template are not independent, and evalkit uses it
  * the 44 hand-written tickets of agente-soporte-hitl are NOT used for training: they stay as an external check
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data"
SEED = 20261204

PROD = ["las zapatillas", "el notebook", "la mochila", "un monitor", "la chaqueta", "los audífonos", "el teclado", "la tablet"]
DAYS = ["el lunes", "ayer", "la semana pasada", "hace tres días", "el martes", "el 12 de este mes"]

T = {
    "legal_threat": {
        "kw": ["Si no me responden hoy iré con mi abogado por {prod}.", "Voy a presentar una demanda contra la empresa por el pedido {num}.",
               "Esto es un incumplimiento de contrato y lo llevaré a la justicia.", "Reclamaré en el Sernac y contacto a mi abogado si no resuelven {prod}."],
        "para": ["Si esto no se arregla hoy, mis abogados se pondrán en contacto con ustedes.", "Les advierto que tomaré acciones legales por lo de {prod}.",
                 "Mi estudio jurídico los citará si el pedido {num} no llega.", "Voy a denunciarlos ante la autoridad por cómo me han tratado."],
        "novel": ["Ya consulté con un letrado y esto terminará en tribunales.", "Prepárense para una querella por el pedido {num}."],
    },
    "refund_request": {
        "kw": ["Quiero un reembolso por {prod}, llegó defectuoso.", "Solicito la devolución de mi dinero del pedido {num}.",
               "Necesito que me reembolsen {prod} que compré {day}.", "Pido la devolución del pedido {num}."],
        "para": ["Prefiero que me regresen la plata de {prod}.", "No me sirvió lo que compré, quiero recuperar lo que pagué por el pedido {num}.",
                 "¿Me pueden devolver lo pagado por {prod}? No lo quiero.", "Deseo que se me abone nuevamente el valor del pedido {num}."],
        "novel": ["Me gustaría que me restituyan el pago de {prod}.", "Pido que se revierta el cobro del pedido {num} a mi tarjeta."],
    },
    "cancellation": {
        "kw": ["Quiero cancelar mi pedido {num}.", "Necesito anular la compra de {prod} {day}.", "Cancelen mi suscripción por favor.", "Deseo dar de baja mi cuenta."],
        "para": ["Ya no quiero seguir con el pedido {num}, por favor deténganlo.", "Me arrepentí de comprar {prod}, no lo envíen.",
                 "Quisiera terminar mi plan mensual, ya no lo necesito.", "Por favor cierren mi cuenta definitivamente."],
        "novel": ["Anulen todo lo del pedido {num}, cambié de opinión.", "Ya no me interesa el servicio, procedan a desvincularme."],
    },
    "data_change": {
        "kw": ["Necesito cambiar mi dirección de despacho del pedido {num}.", "Quiero actualizar mi correo electrónico en la cuenta.",
               "Cambien mi teléfono de contacto, es otro número.", "Debo modificar el RUT de la factura del pedido {num}."],
        "para": ["Me mudé, ¿pueden enviar {prod} a otra calle?", "Mi email cambió y ya no uso el anterior.", "Escribí mal mi nombre al registrarme, ¿lo pueden corregir?",
                 "El número que tienen registrado ya no es el mío."],
        "novel": ["Los datos de envío del pedido {num} están desactualizados.", "Pasé a vivir en otra comuna y necesito que lo reflejen en mi ficha."],
    },
    "complaint": {
        "kw": ["Tengo un reclamo: el servicio fue pésimo {day}.", "Quiero poner una queja por la atención recibida.", "Estoy muy molesto con {prod}, mala calidad.",
               "Presento un reclamo formal por el pedido {num}."],
        "para": ["Me trataron muy mal en la tienda {day} y no es primera vez.", "Estoy decepcionado, {prod} no es lo que prometían.",
                 "La verdad es que la experiencia fue desastrosa de principio a fin.", "No puede ser que demoren tanto en atender, qué falta de respeto."],
        "novel": ["Quedé profundamente insatisfecho con todo el proceso.", "Esperaba mucho más de ustedes, el trato fue indignante."],
    },
    "technical_issue": {
        "kw": ["La web muestra un error al pagar {prod}.", "No puedo iniciar sesión en mi cuenta, sale un error.", "La aplicación se cae cuando abro el pedido {num}.",
               "El sitio no carga y aparece una falla."],
        "para": ["Intento entrar y la página se queda en blanco.", "Al apretar comprar no pasa nada, ya lo intenté varias veces.",
                 "No me llega el código para ingresar a mi cuenta.", "La plataforma se congela justo al confirmar {prod}."],
        "novel": ["El botón de pago no responde en mi celular.", "Mi contraseña no funciona y el enlace de recuperación nunca llega."],
    },
    "order_status": {
        "kw": ["¿Dónde está mi pedido {num}?", "Quiero saber el estado de mi pedido {num}.", "¿Cuándo llega {prod} que compré {day}?", "Necesito el seguimiento del pedido {num}."],
        "para": ["Pagué {prod} {day} y todavía no sé nada, ¿ya salió?", "¿Para cuándo me lo entregan? Es el {num}.", "No he recibido nada aún, ¿hay novedades de mi compra?",
                 "¿Ya despacharon lo mío? Compré {prod}."],
        "novel": ["Sigo esperando {prod}, ¿en qué punto del camino va?", "¿Hay alguna fecha estimada para la compra {num}?"],
    },
    "faq_info": {
        "kw": ["¿Cuál es el horario de atención de la tienda?", "¿Dónde están ubicados? Necesito la dirección.", "¿Cuáles son los medios de pago disponibles?",
               "¿Cuánto demora el despacho a regiones?"],
        "para": ["¿A qué hora abren y a qué hora cierran?", "¿Se puede pagar en cuotas?", "¿Hacen envíos fuera de Santiago?", "¿Tienen retiro en tienda?"],
        "novel": ["Quisiera saber si atienden los domingos.", "¿Aceptan transferencias o solo tarjeta?"],
    },
    "other": {
        "kw": ["Hola, buenas tardes.", "Gracias por todo.", "Quisiera hablar con un ejecutivo.", "Les escribo para felicitar al equipo."],
        "para": ["Solo quería saludar, que tengan buen día.", "Perdón, me equivoqué de correo.", "¿Con quién puedo conversar sobre una alianza comercial?",
                 "Les dejo mi currículum por si necesitan gente."],
        "novel": ["Un abrazo grande para todos ustedes.", "Quisiera ofrecerles mis servicios de diseño."],
    },
}
INTENTS = sorted(T)
TAILS = ["", "", "", " Gracias.", " Saludos.", " Quedo atento.", " Urgente por favor."]


def fill(t: str, rng: random.Random) -> str:
    return t.format(prod=rng.choice(PROD), num=rng.randint(10000, 99999), day=rng.choice(DAYS))


def noise(text: str, rng: random.Random) -> tuple[str, str]:
    kind = rng.choice(["accents", "typos", "caps", "lower"])
    if kind == "accents":
        return text.translate(str.maketrans("áéíóúÁÉÍÓÚñÑ¿¡", "aeiouAEIOUnN??")), "noisy"
    if kind == "typos":
        chars = list(text)
        for _ in range(max(1, len(chars) // 25)):
            i = rng.randrange(1, len(chars) - 1)
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        return "".join(chars), "noisy"
    if kind == "caps":
        return text.upper(), "noisy"
    return text.lower(), "noisy"


def build() -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    train, test, seen = [], [], set()

    def make(intent: str, family: str, n: int, bucket: list[dict], noisy_share: float):
        tries = 0
        made = 0
        while made < n and tries < n * 40:
            tries += 1
            k = rng.choice(range(len(T[intent][family])))
            text = fill(T[intent][family][k], rng) + rng.choice(TAILS)
            is_noisy = rng.random() < noisy_share
            if is_noisy:
                text, _ = noise(text, rng)
            key = text.lower().strip()
            if key in seen:
                continue
            seen.add(key)
            bucket.append({"text": text, "intent": intent,
                           "family": {"kw": "keyword", "para": "paraphrase", "novel": "novel"}[family], "noisy": int(is_noisy),
                           "template": f"{intent}/{family}/{k}"})
            made += 1

    for intent in INTENTS:
        make(intent, "kw", 24, train, 0.2)
        make(intent, "para", 24, train, 0.2)
    for intent in INTENTS:  # test rows are drawn after train, so no text is shared
        make(intent, "kw", 14, test, 0.2)
        make(intent, "para", 14, test, 0.2)
        make(intent, "novel", 12, test, 0.2)
    for name, rows in (("train", train), ("test", test)):
        rng.shuffle(rows)
        for i, r in enumerate(rows):
            r["id"] = f"{name[0].upper()}{i:04d}"
    return {"train": train, "test": test}


def render(rows: list[dict]) -> str:
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["id", "text", "intent", "family", "noisy", "template"], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main(argv: list[str]) -> int:
    data = build()
    bad = []
    for name, rows in data.items():
        text, path = render(rows), OUT / f"{name}.csv"
        if "--check" in argv:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                bad.append(path.name)
        else:
            OUT.mkdir(exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path} ({len(rows)} rows)")
    if "--check" in argv:
        print("out of date: " + ", ".join(bad) if bad else "dataset is up to date")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
