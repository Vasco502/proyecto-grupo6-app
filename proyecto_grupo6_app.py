# ADM-3083 - Proyecto Fin de Semestre
# Caso B: Riesgo y retención de clientes (Banco)
# Ejecutar con:  streamlit run "proyecto_grupo#_app.py"
# El archivo BankChurners.csv debe estar en la misma carpeta que este .py

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import sample_colorscale

st.set_page_config(page_title="Retención de clientes de tarjeta", layout="wide")

# ------------------------------------------------------------------
# 1. Paleta propia y estilo común de los gráficos
# ------------------------------------------------------------------
ACENTO = "#C2452D"   # rojo ladrillo: cancelación / lo que hay que mirar
AZUL = "#1F4E79"     # azul: segundo color
GRIS = "#A7AFB8"     # gris: contexto
GRIS_CLARO = "#E8EBEE"
TEXTO = "#222831"

MIN_GRUPO = 30       # con menos clientes un porcentaje es poco confiable
MIN_FACTOR = 50      # tamaño mínimo de grupo para comparar factores
CONFIG = {"displayModeBar": False}


def estilo(fig, alto=400):
    """Fondo blanco, sin cuadrículas ni leyendas que sobren."""
    fig.update_layout(
        template="simple_white",
        height=alto,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color=TEXTO, size=13),
        margin=dict(l=10, r=10, t=30, b=10),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False, automargin=True)
    fig.update_yaxes(showgrid=False, automargin=True)
    return fig


def mostrar(fig):
    # theme=None: se respeta nuestra paleta y no el tema de Streamlit
    st.plotly_chart(fig, theme=None, config=CONFIG)


def linea_promedio(fig, valor):
    """Línea de referencia con su etiqueta arriba, para que no tape las barras."""
    # line_width y opacity explícitos: la plantilla simple_white pone las líneas de las formas en grosor 0
    fig.add_hline(y=valor, line_dash="dot", line_color=TEXTO, line_width=1.5, opacity=1,
                  layer="below")  # detrás de las barras, para que no tape las cifras
    fig.add_annotation(xref="paper", yref="paper", x=1, y=1.08, showarrow=False,
                       xanchor="right", text=f"┄┄ Promedio de la selección: {valor:.1f}%")


def md(texto):
    """Evita que Streamlit interprete el signo $ como una fórmula."""
    return str(texto).replace("$", "\\$")


# ------------------------------------------------------------------
# 2. Carga y preparación de datos
# ------------------------------------------------------------------
INGRESOS = {
    "Less than $40K": "Menos de $40K",
    "$40K - $60K": "$40K - $60K",
    "$60K - $80K": "$60K - $80K",
    "$80K - $120K": "$80K - $120K",
    "$120K +": "Más de $120K",
    "Unknown": "Desconocido",
}
EDUCACION = {
    "Uneducated": "Sin estudios",
    "High School": "Secundaria",
    "College": "Universidad (en curso)",
    "Graduate": "Graduado",
    "Post-Graduate": "Posgrado",
    "Doctorate": "Doctorado",
    "Unknown": "Desconocido",
}
ESTADO_CIVIL = {
    "Single": "Soltero",
    "Married": "Casado",
    "Divorced": "Divorciado",
    "Unknown": "Desconocido",
}
GENERO = {"F": "Mujer", "M": "Hombre"}
NIVELES_ALERTA = ["Sin señales", "1 señal", "2 señales"]
GRUPOS_PRODUCTOS = ["1 a 2 productos", "3 a 6 productos"]


@st.cache_data
def cargar_datos():
    ruta = Path(__file__).parent / "BankChurners.csv"
    df = pd.read_csv(ruta)

    # Las columnas Naive_Bayes son resultados de un modelo, no datos del cliente
    df = df.drop(columns=[c for c in df.columns if c.startswith("Naive_Bayes")])

    df["Cancelo"] = (df["Attrition_Flag"] == "Attrited Customer").astype(int)
    df["Estado"] = df["Cancelo"].map({0: "Activo", 1: "Canceló"})
    df["Ingreso"] = df["Income_Category"].map(INGRESOS)
    df["Educacion"] = df["Education_Level"].map(EDUCACION)
    df["Estado_civil"] = df["Marital_Status"].map(ESTADO_CIVIL)
    df["Genero"] = df["Gender"].map(GENERO)
    df["Dependientes"] = df["Dependent_count"].astype(str)

    # Rangos para comparar grupos (right=False: incluye el límite inferior)
    inf = float("inf")
    df["Rango_edad"] = pd.cut(
        df["Customer_Age"], [0, 36, 46, 56, inf], right=False,
        labels=["35 o menos", "36 a 45", "46 a 55", "56 o más"])
    df["Rango_transacciones"] = pd.cut(
        df["Total_Trans_Ct"], [0, 40, 60, 80, inf], right=False,
        labels=["Menos de 40", "40 a 59", "60 a 79", "80 o más"])
    df["Rango_monto"] = pd.cut(
        df["Total_Trans_Amt"], [0, 2000, 3500, 5000, inf], right=False,
        labels=["Menos de $2,000", "$2,000 a $3,499", "$3,500 a $4,999", "$5,000 o más"])
    df["Rango_cambio"] = pd.cut(
        df["Total_Ct_Chng_Q4_Q1"], [0, 0.5, 0.7, 0.9, inf], right=False,
        labels=["Menos de 0.50", "0.50 a 0.69", "0.70 a 0.89", "0.90 o más"])
    df["Rango_inactividad"] = pd.cut(
        df["Months_Inactive_12_mon"], [0, 2, 3, 4, inf], right=False,
        labels=["0 a 1 mes", "2 meses", "3 meses", "4 o más meses"])
    df["Rango_saldo"] = pd.cut(
        df["Total_Revolving_Bal"], [0, 1, 1000, 2000, inf], right=False,
        labels=["$0", "$1 a $999", "$1,000 a $1,999", "$2,000 o más"])

    # VARIABLE CALCULADA: nivel de alerta de uso (0, 1 o 2 señales)
    pocas = df["Total_Trans_Ct"] < 50
    caida = df["Total_Ct_Chng_Q4_Q1"] < 0.60
    df["Senales"] = pocas.astype(int) + caida.astype(int)
    df["Nivel_alerta"] = df["Senales"].map(dict(enumerate(NIVELES_ALERTA)))

    df["Productos"] = df["Total_Relationship_Count"].apply(
        lambda n: GRUPOS_PRODUCTOS[0] if n <= 2 else GRUPOS_PRODUCTOS[1])
    return df


def tasas(df, columna, orden=None):
    """Clientes, cancelaciones y % de cancelación por grupo."""
    t = df.groupby(columna, observed=True)["Cancelo"].agg(
        clientes="count", cancelados="sum", tasa="mean")
    if orden is not None:
        t = t.reindex([o for o in orden if o in t.index])
    t["tasa"] = t["tasa"] * 100
    return t.reset_index()


base = cargar_datos()
TASA_BANCO = base["Cancelo"].mean() * 100

# ------------------------------------------------------------------
# 3. Filtros de la barra lateral (afectan a toda la app)
# ------------------------------------------------------------------
st.sidebar.header("Filtros")
st.sidebar.caption("Cambian todas las métricas y los gráficos de las pestañas de análisis.")

edad_min, edad_max = int(base["Customer_Age"].min()), int(base["Customer_Age"].max())
f_edad = st.sidebar.slider("Edad", edad_min, edad_max, (edad_min, edad_max))
f_ingreso = st.sidebar.multiselect(
    "Rango de ingresos (USD al año)", list(INGRESOS.values()), default=list(INGRESOS.values()))
f_genero = st.sidebar.selectbox("Género", ["Todos", "Mujer", "Hombre"])
tarjetas = ["Blue", "Silver", "Gold", "Platinum"]
f_tarjeta = st.sidebar.multiselect("Tipo de tarjeta", tarjetas, default=tarjetas)

df = base[
    base["Customer_Age"].between(*f_edad)
    & base["Ingreso"].isin(f_ingreso)
    & base["Card_Category"].isin(f_tarjeta)
]
if f_genero != "Todos":
    df = df[df["Genero"] == f_genero]

with st.sidebar.expander("Fuentes y uso de IA"):
    st.markdown(
        "**Dataset**\n\n"
        "Sakshigoyal7. (s.f.). *Credit card customers* [Conjunto de datos]. Kaggle. "
        "https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers\n\n"
        "**Inteligencia artificial**\n\n"
        "Anthropic. (2026). *Claude* (versión Claude Sonnet 5.5) "
        "[Modelo de lenguaje grande]. https://claude.ai\n\n"
        "Anthropic. (2026). *Claude* (versión Claude Opus 5.5) "
        "[Modelo de lenguaje grande]. https://claude.ai"
    )

# ------------------------------------------------------------------
# 4. Encabezado y métricas
# ------------------------------------------------------------------
st.title("¿Por qué cancelan la tarjeta nuestros clientes?")
st.markdown(
    "Dashboard para la gerencia: compara la **hipótesis demográfica** (ingresos y edad) con la "
    "**hipótesis de comportamiento** (uso de la tarjeta) para decidir a quién dirigir la campaña de retención."
)

if df.empty:
    st.warning("No hay clientes con esta combinación de filtros. Amplíe la selección en la barra lateral.")
    st.stop()

n_clientes = len(df)
n_cancel = int(df["Cancelo"].sum())
tasa_f = df["Cancelo"].mean() * 100
med = df.groupby("Estado")["Total_Trans_Ct"].median()
alerta_activos = int(((df["Cancelo"] == 0) & (df["Senales"] == 2)).sum())

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Clientes", f"{n_clientes:,}")
m2.metric("Cancelaciones", f"{n_cancel:,}")
dif_banco = tasa_f - TASA_BANCO
m3.metric("Tasa de cancelación", f"{tasa_f:.1f}%",
          delta=f"{dif_banco:+.1f} pp vs. banco",
          delta_color="inverse" if abs(dif_banco) >= 0.05 else "off")
if "Canceló" in med.index and "Activo" in med.index:
    m4.metric("Transacc. si canceló", f"{med['Canceló']:.0f}",
              delta=f"{med['Canceló'] - med['Activo']:+.0f} vs. activos",
              help="Mediana de transacciones en 12 meses de quienes cancelaron.")
elif "Canceló" in med.index:
    m4.metric("Transacc. si canceló", f"{med['Canceló']:.0f}")
else:
    m4.metric("Transacc. si canceló", "Sin datos")
m5.metric("Activos en alerta", f"{alerta_activos:,}",
          help="Clientes con 2 señales: siguen activos, con menos de 50 transacciones en 12 meses "
               "y un índice de cambio Q4/Q1 menor a 0.60.")

if n_clientes < 200:
    st.warning(f"La selección tiene solo {n_clientes} clientes: interprete los porcentajes con cautela.")

tab_demo, tab_comp, tab_factores, tab_propia, tab_concl = st.tabs([
    "1. Hipótesis demográfica",
    "2. Hipótesis de comportamiento",
    "3. ¿Qué explica más?",
    "4. Nuestra pregunta: productos",
    "Conclusiones y recomendaciones",
])

# ------------------------------------------------------------------
# Pestaña 1: demografía
# ------------------------------------------------------------------
with tab_demo:
    st.markdown("### ¿Cancelan más los clientes de menores ingresos o de ciertas edades?")
    st.caption("Hipótesis demográfica: si fuera cierta, la campaña de retención se dirigiría a esos grupos.")
    st.markdown(
        "**Qué muestra:** primero, cuántos clientes de cada grupo cancelan; después, si conviene elegir a quién "
        "llamar por su perfil o por su uso de la tarjeta.\n\n"
        "**Cómo leerla:** en el primer gráfico la barra gris completa es el 100% de los clientes del grupo y la "
        "roja es la parte que canceló. En el segundo, mientras más arriba esté una curva, mejor criterio para "
        "elegir a quién llamar.")

    variables = {
        "Rango de ingresos": ("Ingreso", list(INGRESOS.values())),
        "Rango de edad": ("Rango_edad", ["35 o menos", "36 a 45", "46 a 55", "56 o más"]),
        "Nivel de educación": ("Educacion", list(EDUCACION.values())),
        "Estado civil": ("Estado_civil", list(ESTADO_CIVIL.values())),
        "Número de dependientes": ("Dependientes", [str(i) for i in range(6)]),
        "Género": ("Genero", ["Mujer", "Hombre"]),
    }
    elegida = st.radio("Ver a los clientes según:", list(variables), horizontal=True)
    columna, orden = variables[elegida]
    t = tasas(df, columna, orden)
    # «Desconocido» es dato faltante, no un grupo real: se deja fuera del gráfico
    desc = t[t[columna].astype(str) == "Desconocido"]
    tp = t[t[columna].astype(str) != "Desconocido"].reset_index(drop=True)
    validos = tp[tp["clientes"] >= MIN_GRUPO]
    alto_g = bajo_g = None
    if len(validos) >= 2:
        alto_g = validos.loc[validos["tasa"].idxmax()]
        bajo_g = validos.loc[validos["tasa"].idxmin()]
        brecha = alto_g["tasa"] - bajo_g["tasa"]

    pocas = df[df["Total_Trans_Ct"] < 50]
    muchas = df[df["Total_Trans_Ct"] >= 50]
    activos = df[df["Cancelo"] == 0]["Customer_Age"]
    cancel = df[df["Cancelo"] == 1]["Customer_Age"]

    st.markdown("")
    # Título del gráfico: dice la conclusión
    if alto_g is not None:
        st.markdown(md(f"##### De cada 100 clientes se van entre {bajo_g['tasa']:.0f} y {alto_g['tasa']:.0f}, "
                       f"según {elegida.lower()}: casi no cambia"))
    else:
        st.markdown("##### No hay suficientes clientes para comparar grupos con estos filtros")

    col_graf, col_txt = st.columns([3, 2], gap="large")

    # ---- Gráfico: barras superpuestas. Barra completa = 100% del grupo; roja = los que cancelaron ----
    with col_graf:
        st.markdown(
            f"<span style='color:#6B7480;font-size:0.9rem'>"
            f"<span style='color:{GRIS}'>■</span> Todos los clientes del grupo (100%) &nbsp;&nbsp; "
            f"<span style='color:{ACENTO}'>■</span> Los que cancelaron</span>", unsafe_allow_html=True)
        if len(tp):
            nombres = [f"{getattr(f, columna)}  ({f.clientes:,})" for f in tp.itertuples()]
            colores_c = [ACENTO if (alto_g is not None and g == alto_g[columna]) else "#E0A397"
                         for g in tp[columna]]
            fig = go.Figure()
            fig.add_trace(go.Bar(
                y=nombres, x=[100] * len(tp), orientation="h", marker_color=GRIS_CLARO, width=0.6,
                hoverinfo="skip"))
            fig.add_trace(go.Bar(
                y=nombres, x=tp["tasa"], orientation="h", marker_color=colores_c, width=0.6,
                text=[f"<b>{v:.1f}%</b>" for v in tp["tasa"]], textposition="outside",
                textfont=dict(size=15, color=TEXTO), cliponaxis=False,
                customdata=tp[["clientes", "cancelados"]],
                hovertemplate="%{y}<br>Cancelaron: %{customdata[1]:,} de %{customdata[0]:,} (%{x:.1f}%)"
                              "<extra></extra>"))
            estilo(fig, max(240, 56 * len(tp) + 30))
            fig.update_layout(barmode="overlay", margin=dict(l=10, r=10, t=5, b=5))
            fig.update_xaxes(range=[0, 100], visible=False)
            fig.update_yaxes(autorange="reversed", showline=False, ticks="")
            mostrar(fig)
            notas = [f"Entre paréntesis, el número de clientes de cada grupo. En toda la selección cancela el {tasa_f:.1f}%."]
            if len(desc):
                d = desc.iloc[0]
                notas.append(f"No se grafica «Desconocido» ({int(d['clientes']):,} clientes, {d['tasa']:.1f}% cancela): "
                             "es dato faltante, no un grupo real.")
            if (tp["clientes"] < MIN_GRUPO).any():
                notas.append(f"Hay grupos con menos de {MIN_GRUPO} clientes: no se usan para destacar diferencias.")
            st.caption(" ".join(notas))

    # ---- Qué vemos: dato, observación, patrón (cambian con los filtros) ----
    with col_txt:
        st.markdown("**Qué vemos**")
        if alto_g is not None:
            st.markdown(md(
                f"- **Dato:** de {int(alto_g['clientes']):,} clientes de «{alto_g[columna]}», "
                f"{int(alto_g['cancelados']):,} cancelaron.\n"
                f"- **Observación:** es el grupo que más cancela ({alto_g['tasa']:.1f}%); el que menos, "
                f"«{bajo_g[columna]}» ({bajo_g['tasa']:.1f}%).\n"
                f"- **Patrón:** entre uno y otro hay solo **{brecha:.1f} puntos**"
                + (f", y la edad típica es casi igual: {cancel.median():.0f} años en quienes cancelan y "
                   f"{activos.median():.0f} en quienes siguen." if len(cancel) and len(activos) else ".")))
        else:
            st.markdown(f"La selección tiene {n_clientes:,} clientes y una cancelación de {tasa_f:.1f}%. "
                        "Amplíe los filtros para comparar grupos.")

    # ---- Gráfico 2: ¿a quién llamar primero? Curva de captura de cancelaciones ----
    st.markdown("---")
    st.markdown("### ¿A quiénes llamamos primero?")
    n_tot_c = int(df["Cancelo"].sum())
    if len(df) >= 200 and n_tot_c >= 20 and len(pocas) and len(muchas):
        azar = np.random.RandomState(0).rand(len(df)) * 1e-6      # desempate fijo
        # Estrategia A: por perfil (ingreso y edad); llama primero a los grupos que más cancelan
        punt_dem = df.groupby(["Ingreso", "Rango_edad"], observed=True)["Cancelo"].transform("mean").values + azar
        # Estrategia B: por uso; llama primero a quien menos transacciones hizo
        punt_uso = -df["Total_Trans_Ct"].values + azar * 1e3

        malla = np.linspace(0, 100, 201)

        def captura(punt):
            orden_ = np.argsort(-punt, kind="stable")
            acum = np.cumsum(df["Cancelo"].values[orden_]) / n_tot_c * 100
            x_ = np.arange(1, len(df) + 1) / len(df) * 100
            return np.interp(malla, np.r_[0, x_], np.r_[0, acum])

        y_dem, y_uso = captura(punt_dem), captura(punt_uso)
        p_ref = len(pocas) / len(df) * 100                           # % de clientes con menos de 50 transacciones
        g_dem, g_uso = float(np.interp(p_ref, malla, y_dem)), float(np.interp(p_ref, malla, y_uso))
        n_llamar = len(pocas)
        c_uso = int(pocas["Cancelo"].sum())

        st.markdown(md(f"##### Llamando al {p_ref:.0f}% de los clientes, elegidos por perfil alcanzamos al "
                       f"{g_dem:.0f}% de los que se van; elegidos por uso de la tarjeta, al {g_uso:.0f}%"))
        col_g2, col_t2 = st.columns([3, 2], gap="large")
        with col_g2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=malla, y=malla, mode="lines", hoverinfo="skip",
                                     line=dict(color=GRIS, width=1.5, dash="dot")))
            fig.add_trace(go.Scatter(x=malla, y=y_dem, mode="lines", line=dict(color="#6B7480", width=3),
                                     hovertemplate="Clientes llamados: %{x:.0f}%<br>Cancelaciones alcanzadas: %{y:.0f}%"
                                                   "<extra>Por ingreso y edad</extra>"))
            fig.add_trace(go.Scatter(x=malla, y=y_uso, mode="lines", line=dict(color=ACENTO, width=4),
                                     fill="tonexty", fillcolor="rgba(194,69,45,0.14)",
                                     hovertemplate="Clientes llamados: %{x:.0f}%<br>Cancelaciones alcanzadas: %{y:.0f}%"
                                                   "<extra>Por uso de la tarjeta</extra>"))
            fig.add_shape(type="line", x0=p_ref, x1=p_ref, y0=0, y1=g_uso, line=dict(color=TEXTO, width=1, dash="dot"))
            fig.add_trace(go.Scatter(x=[p_ref, p_ref], y=[g_dem, g_uso], mode="markers", hoverinfo="skip",
                                     marker=dict(size=11, color=["#6B7480", ACENTO], line=dict(color="white", width=2))))
            fig.add_annotation(x=p_ref, y=g_uso, ax=70, ay=38, text=f"<b>Por uso de la tarjeta: {g_uso:.0f}%</b>",
                               showarrow=True, arrowcolor=ACENTO, arrowwidth=1.5, arrowhead=0,
                               font=dict(color=ACENTO, size=14), xanchor="left")
            fig.add_annotation(x=p_ref, y=g_dem, ax=60, ay=34, text=f"<b>Por ingreso y edad: {g_dem:.0f}%</b>",
                               showarrow=True, arrowcolor="#6B7480", arrowwidth=1.5, arrowhead=0,
                               font=dict(color="#6B7480", size=14), xanchor="left")
            fig.add_annotation(x=82, y=74, text="Al azar", showarrow=False, font=dict(color=GRIS, size=13),
                               textangle=-33)
            estilo(fig, 420)
            fig.update_xaxes(title="% de clientes llamados (de mayor a menor riesgo)", range=[0, 100],
                             ticksuffix="%", dtick=20)
            fig.update_yaxes(title="% de las cancelaciones que alcanzamos", range=[0, 100],
                             ticksuffix="%", dtick=20)
            mostrar(fig)
            st.caption("Cada curva ordena a los clientes de mayor a menor riesgo según un criterio y suma cuántas "
                       "cancelaciones quedan dentro de los llamados. Mientras más arriba, mejor criterio. "
                       "Es una referencia calculada con los mismos datos.")
        with col_t2:
            st.markdown("**Qué vemos**")
            st.markdown(md(
                f"- **Dato:** {n_llamar:,} clientes hicieron menos de 50 transacciones en el año; "
                f"{c_uso:,} de ellos cancelaron.\n"
                f"- **Observación:** llamar a ese {p_ref:.0f}% alcanza al **{g_uso:.0f}%** de las cancelaciones. "
                f"Con el mismo número de llamadas, elegir por ingreso y edad alcanza al **{g_dem:.0f}%**.\n"
                f"- **Patrón:** el perfil rinde casi como llamar al azar ({p_ref:.0f}%); el uso de la tarjeta "
                f"rinde {g_uso / max(g_dem, 1):.1f} veces más."))
        st.info(md(
            f"**Insight:** la diferencia entre el grupo que más y el que menos cancela por perfil es de solo "
            f"{brecha:.1f} puntos" if alto_g is not None else "**Insight:** el perfil del cliente separa poco"
        ) + md(
            f". Para la misma campaña de {n_llamar:,} llamadas, elegir por uso de la tarjeta se alcanza a "
            f"{c_uso:,} de las cancelaciones registradas, frente a unas {int(g_dem / 100 * n_tot_c):,} si se elige "
            "por ingreso y edad. **Recomendación: dirigir la campaña por uso, no por perfil.**"))
    else:
        st.info("Con estos filtros hay muy pocos clientes o cancelaciones para comparar estrategias de campaña. "
                "Amplíe la selección en la barra lateral.")


# ------------------------------------------------------------------
# Pestaña 2: comportamiento
# ------------------------------------------------------------------
with tab_comp:
    st.markdown(
        "**Qué muestra:** cómo usan la tarjeta los clientes que cancelaron frente a los que siguen activos. "
        "En el gráfico de dispersión cada punto es un cliente: el eje horizontal es su número de transacciones "
        "y el vertical el monto que transó en los últimos 12 meses. El rectángulo punteado marca la zona de "
        "mayor riesgo, y los botones permiten ver a los clientes que cancelan, a los que siguen o a ambos. "
        "Abajo, la línea muestra qué porcentaje de clientes cancela según cuántos meses pasó sin usar la tarjeta."
    )

   # ------------------------------------------------------------------
    # Gráfico de dispersión y zona de mayor riesgo
    # ------------------------------------------------------------------
    activos_c = df[df["Estado"] == "Activo"]
    cancel_c = df[df["Estado"] == "Canceló"]

    # Zona de mayor riesgo: menos de 60 transacciones y menos de $3,000
    UMBRAL_TRANS = 60
    UMBRAL_MONTO = 3000
    texto_monto = f"{UMBRAL_MONTO // 1000} mil dólares"

    en_zona = (
        (df["Total_Trans_Ct"] < UMBRAL_TRANS) &
        (df["Total_Trans_Amt"] < UMBRAL_MONTO)
    )

    n_act, n_can = len(activos_c), len(cancel_c)

    z_act = int(en_zona[df["Cancelo"] == 0].sum())
    z_can = int(en_zona[df["Cancelo"] == 1].sum())

    pct_act = z_act / n_act * 100 if n_act else 0
    pct_can = z_can / n_can * 100 if n_can else 0

    n_zona = int(en_zona.sum())
    tasa_zona = z_can / n_zona * 100 if n_zona else 0

    # Selector de grupo
    VISTAS = {
        "Ambos": ["Activo", "Canceló"],
        "Clientes que cancelan": ["Canceló"],
        "Clientes que siguen": ["Activo"],
    }

    opciones = list(VISTAS)

    if hasattr(st, "segmented_control"):
        vista = st.segmented_control(
            "Vista del gráfico",
            opciones,
            default="Ambos",
            key="vista_dispersion",
            label_visibility="collapsed"
        )
    else:
        vista = st.radio(
            "Vista del gráfico",
            opciones,
            index=0,
            horizontal=True,
            key="vista_dispersion",
            label_visibility="collapsed"
        )

    vista = vista or "Ambos"
    estados = VISTAS[vista]
    datos_vista = df[df["Estado"].isin(estados)]

    # Título según la vista
    if vista == "Clientes que cancelan":
        if n_can:
            titulo = (
                f"El {pct_can:.0f}% de los clientes que cancelaron realizaron menos de "
                f"{UMBRAL_TRANS} transacciones por un monto menor a los {texto_monto} en el año."
            )
        else:
            titulo = "Transacciones y monto de los clientes que cancelaron"

    elif vista == "Clientes que siguen":
        if n_act and n_zona:
            titulo = (
                f"{z_act:,} clientes activos ({pct_act:.0f}%) están en la zona de mayor riesgo "
                f"de cancelación cuya tasa es del {tasa_zona:.0f}%."
            )
        else:
            titulo = "Transacciones y monto de los clientes activos"

    else:
        if n_zona and n_act and n_can:
            titulo = (
                f"La zona de mayor riesgo (con una tasa de cancelación del {tasa_zona:.0f}%) se "
                f"encuentra por debajo de las {UMBRAL_TRANS} transacciones realizadas por un monto "
                f"menor a {texto_monto} anuales."
            )
        else:
            titulo = "Transacciones y monto de los clientes de la selección"

    st.subheader(md(titulo))

    # ------------------------------------------------------------------
    # Botones de escala: aparecen únicamente para los clientes que cancelan
    # ------------------------------------------------------------------
    intervalo_reducido = False

    if vista == "Clientes que cancelan":
        if hasattr(st, "segmented_control"):
            escala = st.segmented_control(
                "Escala del gráfico",
                ["Normal", "Intervalo reducido"],
                default="Normal",
                key="zoom_cancelados",
                label_visibility="collapsed"
            )
        else:
            escala = st.radio(
                "Escala del gráfico",
                ["Normal", "Intervalo reducido"],
                index=0,
                horizontal=True,
                key="zoom_cancelados",
                label_visibility="collapsed"
            )

        intervalo_reducido = escala == "Intervalo reducido"

    if datos_vista.empty:
        st.info("No hay clientes de este grupo con los filtros actuales.")

    else:
        fig = go.Figure()

        # Rangos originales calculados con todos los clientes de la selección
        x_min, x_max = (
            df["Total_Trans_Ct"].min(),
            df["Total_Trans_Ct"].max()
        )

        y_max = df["Total_Trans_Amt"].max()
        x_ini = max(x_min - 5, 0)

        # Zona de mayor riesgo
        fig.add_shape(
            type="rect",
            x0=x_ini,
            x1=UMBRAL_TRANS,
            y0=0,
            y1=UMBRAL_MONTO,
            fillcolor="rgba(34, 40, 49, 0.07)",
            line=dict(color="#555557", width=1.6, dash="dash"),
            opacity=1,
            layer="below"
        )

        # Posiciones de las etiquetas según la escala seleccionada
        if intervalo_reducido:
            posicion_activo = (72, 5400)
            posicion_cancelado = (72, 5400)
        else:
            posicion_activo = (x_max * 0.84, y_max * 0.085)
            posicion_cancelado = (x_max * 0.24, y_max * 0.62)

        # Grupos: estado, nombre, color, opacidad dentro/fuera,
        # posición de etiqueta, punto señalado, clientes en zona, total y porcentaje
        grupos = [
            (
                "Activo",
                "activos",
                AZUL,
                0.45,
                0.16,
                posicion_activo,
                (UMBRAL_TRANS, UMBRAL_MONTO * 0.5),
                z_act,
                n_act,
                pct_act
            ),
            (
                "Canceló",
                "cancelados",
                ACENTO,
                0.70,
                0.28,
                posicion_cancelado,
                ((x_ini + UMBRAL_TRANS) / 2, UMBRAL_MONTO),
                z_can,
                n_can,
                pct_can
            ),
        ]

        grupos = [g for g in grupos if g[0] in estados]

        # Un punto por cliente
        for estado, plural, color, a_in, a_out, _, _, _, _, _ in grupos:
            d = df[df["Estado"] == estado]

            if d.empty:
                continue

            opacidad = en_zona[d.index].map({
                True: a_in,
                False: a_out
            }).tolist()

            fig.add_trace(
                go.Scatter(
                    x=d["Total_Trans_Ct"],
                    y=d["Total_Trans_Amt"],
                    mode="markers",
                    marker=dict(
                        size=5,
                        color=color,
                        opacity=opacidad
                    ),
                    hovertemplate=(
                        "Transacciones: %{x}<br>"
                        "Monto: $%{y:,.0f}"
                        f"<extra>{plural.capitalize()}</extra>"
                    )
                )
            )

        # Etiquetas de los grupos
        for estado, plural, color, _, _, (lx, ly), (tx, ty), z, n, pct in grupos:
            if n == 0:
                continue

            fig.add_annotation(
                x=tx,
                y=ty,
                ax=lx,
                ay=ly,
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=0,
                arrowcolor=color,
                arrowwidth=1.5,
                text=f"<b>● {plural.capitalize()} {pct:.0f}%<br>{z:,} clientes</b>",
                align="left",
                font=dict(color=color, size=13),
                bgcolor="white",
                bordercolor=color,
                borderwidth=1.5,
                borderpad=5
            )

        # Formato general del gráfico
        estilo(fig, 520)

        # Aplicar el rango correspondiente a cada botón
        if intervalo_reducido:
            fig.update_xaxes(
                title="Número de transacciones en 12 meses",
                range=[0, 80],
                dtick=10
            )

            fig.update_yaxes(
                title="Monto transado en 12 meses (USD)",
                tickformat="~s",
                tickprefix="$",
                dtick=1000,
                range=[0, 6000]
            )

        else:
            fig.update_xaxes(
                title="Número de transacciones en 12 meses",
                range=[x_ini, x_max + 5]
            )

            fig.update_yaxes(
                title="Monto transado en 12 meses (USD)",
                tickformat="~s",
                tickprefix="$",
                dtick=1000,
                range=[0, y_max * 1.05]
            )

        mostrar(fig)

        # Texto que cambia con los filtros y con la vista
        regla = (
            f"menos de {UMBRAL_TRANS} transacciones "
            f"y menos de ${UMBRAL_MONTO:,}"
        )

        n_fuera = len(df) - n_zona
        tasa_fuera = (
            (n_can - z_can) / n_fuera * 100
            if n_fuera else 0
        )

        if vista == "Clientes que cancelan":
            st.info(md(
                f"Con los filtros actuales, **{z_can:,} de los {n_can:,} clientes que cancelaron** "
                f"({pct_can:.0f}%) hicieron {regla} en el año."
            ))

        elif vista == "Clientes que siguen":
            st.info(md(
                f"Con los filtros actuales, **{z_act:,} de los {n_act:,} clientes activos** "
                f"({pct_act:.0f}%) hicieron {regla} en el año. En esta zona cancela el "
                f"**{tasa_zona:.0f}%**, frente al **{tasa_fuera:.0f}%** fuera de ella: "
                "son los clientes a quienes conviene dirigir la campaña de retención."
            ))

        elif n_act and n_can:
            st.info(md(
                f"Con los filtros actuales, la zona de mayor riesgo ({regla}) reúne al "
                f"**{n_zona / len(df) * 100:.0f}% de los clientes** pero al "
                f"**{pct_can:.0f}% de los que cancelaron**. Cancela el "
                f"**{tasa_zona:.0f}%** de sus clientes, frente al "
                f"**{tasa_fuera:.0f}%** de los que están fuera de ella."
            ))

        else:
            st.info(
                f"La selección tiene {n_clientes:,} clientes y no incluye "
                "los dos grupos (activos y cancelados)."
            )

    # ------------------------------------------------------------------
    # Gráfico de líneas: cancelación según meses de inactividad
    # Es independiente del gráfico de dispersión: solo usa `df` (filtros de la barra lateral),
    # no los botones de vista ni de escala. Sus variables llevan el prefijo `ina_`.
    # ------------------------------------------------------------------
    st.markdown("---")
    ina_t = tasas(df, "Months_Inactive_12_mon")
    ina_ok = ina_t[ina_t["clientes"] >= MIN_GRUPO].reset_index(drop=True)
    ina_fuera = ina_t[ina_t["clientes"] < MIN_GRUPO]

    def ina_ordinal(n):
        n = int(n)
        return "1.er" if n == 1 else f"{n}.º"

    if len(ina_ok) >= 2:
        ina_pico = ina_ok.loc[ina_ok["tasa"].idxmax()]
        ina_mes = int(ina_pico["Months_Inactive_12_mon"])
        st.subheader(f"El {ina_ordinal(ina_mes)} mes de inactividad es el mes más crítico por tener una "
                     "tasa de cancelación superior a las demás")

        ina_col_graf, ina_col_txt = st.columns([3, 2], gap="large")
        with ina_col_graf:
            ina_y = ina_ok["tasa"].tolist()
            # Etiqueta debajo del punto cuando es un mínimo local: así no la tapa la línea ni tapa a la línea
            ina_pos = []
            for i, v in enumerate(ina_y):
                ant = ina_y[i - 1] if i > 0 else None
                sig = ina_y[i + 1] if i < len(ina_y) - 1 else None
                vecinos = [x_ for x_ in (ant, sig) if x_ is not None]
                if all(v < x_ for x_ in vecinos):          # mínimo: debajo
                    ina_pos.append("bottom center")
                elif all(v > x_ for x_ in vecinos):        # máximo: encima
                    ina_pos.append("top center")
                elif ant is not None and sig is not None and ant < v < sig:   # la línea sube: arriba a la izquierda
                    ina_pos.append("top left")
                elif ant is not None and sig is not None and ant > v > sig:   # la línea baja: arriba a la derecha
                    ina_pos.append("top right")
                else:
                    ina_pos.append("top center")
            ina_mx = ina_y and max(ina_y)
            fig = go.Figure(go.Scatter(
                x=ina_ok["Months_Inactive_12_mon"], y=ina_y, mode="lines+markers+text",
                line=dict(color=GRIS, width=3),
                marker=dict(size=[16 if m == ina_mes else 10 for m in ina_ok["Months_Inactive_12_mon"]],
                            color=[ACENTO if m == ina_mes else "#6B7480" for m in ina_ok["Months_Inactive_12_mon"]]),
                text=[f"{v:.1f}%" for v in ina_y], textposition=ina_pos, textfont=dict(size=14),
                customdata=ina_ok[["clientes", "cancelados"]],
                hovertemplate="%{x} meses sin uso<br>Cancelación: %{y:.1f}%<br>Cancelaron %{customdata[1]:,} "
                              "de %{customdata[0]:,}<extra></extra>"))
            ina_i_pico = int(ina_ok["tasa"].idxmax())
            fig.add_annotation(
                x=ina_mes, y=ina_mx, ax=-95 if ina_i_pico >= len(ina_ok) / 2 else 95, ay=-45,
                showarrow=True, arrowhead=0, arrowwidth=1.5, arrowcolor=ACENTO,
                text="<b>Tasa de cancelación más alta</b>", font=dict(color=ACENTO, size=14),
                xanchor="right" if ina_i_pico >= len(ina_ok) / 2 else "left")
            estilo(fig, 440)
            fig.update_xaxes(title="Meses de inactividad (últimos 12 meses)", dtick=1)
            fig.update_yaxes(visible=False, range=[-max(ina_mx, 1) * 0.15, max(ina_mx, 1) * 1.3])
            mostrar(fig)
            if len(ina_fuera):
                ina_meses_f = ", ".join(str(int(m)) for m in ina_fuera["Months_Inactive_12_mon"])
                st.caption(f"No se grafica el mes {ina_meses_f} de inactividad: tiene menos de {MIN_GRUPO} "
                           "clientes con los filtros actuales y su porcentaje no es confiable.")

        with ina_col_txt:
            ina_prim = ina_ok.iloc[0]
            ina_sig = ina_ok.iloc[1]
            ina_txt = (
                f"Con los filtros actuales, la cancelación es **{ina_prim['tasa']:.1f}%** con "
                f"{ina_ordinal(ina_prim['Months_Inactive_12_mon'])} mes sin usar la tarjeta y llega al máximo, "
                f"**{ina_pico['tasa']:.1f}%**, con {int(ina_pico['Months_Inactive_12_mon'])} meses "
                f"({int(ina_pico['cancelados']):,} de {int(ina_pico['clientes']):,} clientes).")
            if ina_prim["tasa"] > 0 and ina_sig["tasa"] > ina_prim["tasa"]:
                ina_txt += (f"\n\nEl salto importante ocurre al pasar a {int(ina_sig['Months_Inactive_12_mon'])} "
                            f"meses: la tasa se multiplica por **{ina_sig['tasa'] / ina_prim['tasa']:.1f}**.")
            ina_txt += "\n\nTasa = clientes que cancelaron ÷ clientes del grupo × 100."
            st.info(md(ina_txt))

        with st.expander("Ver tabla de datos del gráfico"):
            ina_tabla = ina_t.set_index("Months_Inactive_12_mon").reindex(range(0, 7), fill_value=0)
            ina_tabla["activos"] = ina_tabla["clientes"] - ina_tabla["cancelados"]
            ina_tabla["tasa"] = ina_tabla["tasa"].where(ina_tabla["clientes"] > 0)
            ina_tabla = ina_tabla[["clientes", "cancelados", "activos", "tasa"]]
            ina_tabla.columns = ["Clientes", "Cancelaron", "Activos", "Tasa de cancelación (%)"]
            ina_tabla.index.name = "Meses de inactividad"
            st.dataframe(ina_tabla.style.format({"Tasa de cancelación (%)": "{:.1f}"}, na_rep="Sin registros"))
    else:
        st.subheader("Cancelación según meses de inactividad")
        st.write("No hay suficientes clientes en la selección para comparar meses de inactividad.")


# ------------------------------------------------------------------
# Pestaña 3: comparación de factores
# ------------------------------------------------------------------
with tab_factores:
    st.markdown(
        "**Qué muestra:** para poner todos los factores en la misma escala, calculamos la **brecha**: "
        "la tasa del grupo que más cancela menos la del grupo que menos cancela. "
        f"Mientras mayor la brecha, mejor separa ese factor. Solo se usan grupos con al menos {MIN_FACTOR} "
        "clientes y se excluye «Desconocido»."
    )
    factores = [
        ("Número de transacciones", "Rango_transacciones", "Comportamiento"),
        ("Cambio en transacciones Q4/Q1", "Rango_cambio", "Comportamiento"),
        ("Monto transado", "Rango_monto", "Comportamiento"),
        ("Saldo rotativo", "Rango_saldo", "Comportamiento"),
        ("Meses inactivo", "Rango_inactividad", "Comportamiento"),
        ("Ingresos", "Ingreso", "Demográfico"),
        ("Edad", "Rango_edad", "Demográfico"),
        ("Educación", "Educacion", "Demográfico"),
        ("Estado civil", "Estado_civil", "Demográfico"),
        ("Dependientes", "Dependientes", "Demográfico"),
        ("Género", "Genero", "Demográfico"),
    ]
    filas = []
    for nombre, col, tipo in factores:
        g = tasas(df, col)
        g = g[(g["clientes"] >= MIN_FACTOR) & (g[col].astype(str) != "Desconocido")]
        if len(g) >= 2:
            a = g.loc[g["tasa"].idxmax()]
            b = g.loc[g["tasa"].idxmin()]
            filas.append(dict(factor=nombre, tipo=tipo, brecha=a["tasa"] - b["tasa"],
                              alto=str(a[col]), tasa_alta=a["tasa"],
                              bajo=str(b[col]), tasa_baja=b["tasa"]))
    brechas = pd.DataFrame(filas)

    if brechas.empty:
        st.warning("La selección es demasiado pequeña para comparar factores. Amplíe los filtros.")
    else:
        brechas = brechas.sort_values("brecha")
        mejor_c = brechas[brechas["tipo"] == "Comportamiento"]["brecha"].max()
        mejor_d = brechas[brechas["tipo"] == "Demográfico"]["brecha"].max()
        if pd.notna(mejor_c) and pd.notna(mejor_d):
            if mejor_c > mejor_d:
                st.subheader(f"El comportamiento separa más: hasta {mejor_c:.0f} puntos de brecha "
                             f"frente a {mejor_d:.0f} de la demografía")
            else:
                st.subheader(f"En esta selección la demografía separa tanto o más: {mejor_d:.0f} puntos "
                             f"frente a {mejor_c:.0f} del comportamiento")
        else:
            st.subheader("Brecha de cancelación por factor")
        st.markdown(
            f"<span style='color:{ACENTO}'>● Comportamiento</span> &nbsp;&nbsp; "
            f"<span style='color:{AZUL}'>● Demográfico</span>", unsafe_allow_html=True)
        colores = [ACENTO if t_ == "Comportamiento" else AZUL for t_ in brechas["tipo"]]
        fig = go.Figure()
        for fac, val, color in zip(brechas["factor"], brechas["brecha"], colores):
            fig.add_shape(type="line", x0=0, x1=val, y0=fac, y1=fac,
                          line=dict(color=color, width=3))
        fig.add_trace(go.Scatter(
            x=brechas["brecha"], y=brechas["factor"], mode="markers+text",
            marker=dict(color=colores, size=14),
            text=[f"{v:.1f} pp" for v in brechas["brecha"]], textposition="middle right",
            cliponaxis=False, customdata=brechas[["alto", "tasa_alta", "bajo", "tasa_baja"]],
            hovertemplate="<b>%{y}</b><br>Más: %{customdata[0]} (%{customdata[1]:.1f}%)"
                          "<br>Menos: %{customdata[2]} (%{customdata[3]:.1f}%)<extra></extra>"))
        estilo(fig, 460)
        fig.update_xaxes(visible=False, range=[0, max(brechas["brecha"].max(), 1) * 1.15])
        mostrar(fig)

    # Variable calculada
    st.markdown("---")
    st.markdown(
        "#### Variable calculada: nivel de alerta de uso\n"
        "Columna nueva que suma dos señales por cliente (de 0 a 2):\n"
        "1. **Pocas transacciones:** Menos de 50 transacciones en 12 meses.\n"
        "2. **Uso en caída:** el número de transacciones (en el 4.º trimestre hizo menos del 60% "
        "de las transacciones del 1.º).\n\n"
        "Los cortes los fijamos después de explorar estos mismos datos."
    )
    ta = tasas(df, "Nivel_alerta", NIVELES_ALERTA)
    dos = ta[ta["Nivel_alerta"] == "2 señales"]
    col1, col2 = st.columns([3, 2])
    with col1:
        if n_cancel and len(dos):
            parte_cancel = dos["cancelados"].iloc[0] / n_cancel * 100
            parte_clientes = dos["clientes"].iloc[0] / n_clientes * 100
            st.subheader(f"Los clientes con 2 señales son el {parte_clientes:.0f}% del total y suman "
                         f"el {parte_cancel:.0f}% de las cancelaciones")
        else:
            st.subheader("Cancelaciones por nivel de alerta")
        if n_cancel:
            # Gráfico de cuadritos (waffle): cada cuadrito es el 1% del grupo.
            # Compara qué parte de los clientes y qué parte de las cancelaciones tiene cada nivel.
            mapa_color = {"Sin señales": GRIS_CLARO, "1 señal": GRIS, "2 señales": ACENTO}
            orden_relleno = ["2 señales", "1 señal", "Sin señales"]  # el rojo primero, desde abajo
            n_cli = df["Nivel_alerta"].value_counts().reindex(orden_relleno, fill_value=0)
            n_can = (df.loc[df["Cancelo"] == 1, "Nivel_alerta"]
                     .value_counts().reindex(orden_relleno, fill_value=0))

            def cuadritos(conteos):
                """Reparte 100 cuadritos según el peso de cada nivel (método del mayor residuo)."""
                exacto = conteos / conteos.sum() * 100
                enteros = exacto.astype(int)
                faltan = int(100 - enteros.sum())
                resto = (exacto - enteros).sort_values(ascending=False)
                for nivel in resto.index[:faltan]:
                    enteros[nivel] += 1
                return enteros

            fig = go.Figure()
            for grupo, conteos, x0 in [("clientes", n_cli, 0), ("cancelaciones", n_can, 12)]:
                piezas = cuadritos(conteos)
                niveles = [n for n in orden_relleno for _ in range(int(piezas[n]))]
                z = [[0] * 10 for _ in range(10)]
                textos = [[""] * 10 for _ in range(10)]
                for k, nivel in enumerate(niveles):
                    fila, c = divmod(k, 10)
                    z[fila][c] = NIVELES_ALERTA.index(nivel)
                    textos[fila][c] = (f"{nivel}<br>{int(conteos[nivel]):,} {grupo} "
                                       f"({conteos[nivel] / conteos.sum() * 100:.1f}%)")
                fig.add_trace(go.Heatmap(
                    z=z, x=[x0 + c for c in range(10)], y=list(range(10)),
                    text=textos, hovertemplate="%{text}<extra></extra>",
                    zmin=0, zmax=2, showscale=False, xgap=3, ygap=3,
                    colorscale=[[0, GRIS_CLARO], [0.33, GRIS_CLARO], [0.33, GRIS],
                                [0.67, GRIS], [0.67, ACENTO], [1, ACENTO]],
                ))
                fig.add_annotation(x=x0 + 4.5, y=9.7, text=f"De cada 100 <b>{grupo}</b>",
                                   showarrow=False, yanchor="bottom", font=dict(size=14))
            estilo(fig, 360)
            fig.update_xaxes(visible=False, range=[-0.7, 21.7], constrain="domain")
            fig.update_yaxes(visible=False, range=[-0.7, 10.9], constrain="domain",
                             scaleanchor="x", scaleratio=1)
            fig.update_layout(margin=dict(l=10, r=10, t=20, b=10))
            mostrar(fig)
            st.markdown(
                " &nbsp;&nbsp; ".join(
                    f"<span style='color:{mapa_color[n]}'>■</span> {n}" for n in orden_relleno),
                unsafe_allow_html=True)
        else:
            st.write("No hay cancelaciones en la selección.")
    with col2:
        resumen = " · ".join(
            f"{r['Nivel_alerta']}: **{r['tasa']:.1f}%** de {int(r['clientes']):,}"
            for _, r in ta.iterrows())
        texto = f"Tasa de cancelación por nivel de alerta con los filtros actuales: {resumen}."
        if not brechas.empty:
            top = brechas.iloc[-1]
            texto += (f"\n\nEl factor que más separa es **{top['factor']}**: "
                      f"{top['alto']} cancela {top['tasa_alta']:.1f}% y {top['bajo']}, "
                      f"{top['tasa_baja']:.1f}%.")
        st.info(md(texto))
        st.caption("Estos resultados muestran asociación, no causa: parte de la caída de uso puede ocurrir "
                   "porque el cliente ya había decidido irse.")

# ------------------------------------------------------------------
# Pestaña 4: pregunta propia
# ------------------------------------------------------------------
with tab_propia:
    st.markdown("### ¿Tener más productos con el banco se asocia con menos cancelaciones, "
                "y cuándo conviene ofrecerle otro a un cliente?")
    st.markdown(
        "**Cómo surgió:** las dos hipótesis del banco miran quién es el cliente y cuánto usa la tarjeta, "
        "pero no qué tan vinculado está con el banco.\n\n"
        "**Para qué sirve:** ofrecer otro producto es una acción concreta que la gerencia puede incluir en la campaña.\n\n"
        "**Cómo leerla:** cada fila es un nivel de alerta de uso. El punto azul es la cancelación de quienes tienen "
        "3 o más productos y el rojo, la de quienes tienen 1 o 2. La distancia entre ambos es lo que baja la "
        "cancelación al tener más productos."
    )

    GP_POCOS, GP_VARIOS = GRUPOS_PRODUCTOS[0], "3 a 6 productos"
    p_resumen = tasas(df, "Productos", GRUPOS_PRODUCTOS).set_index("Productos")
    p_celda = df.groupby(["Senales", "Productos"])["Cancelo"].agg(["count", "sum", "mean"])

    # Un nivel de alerta se muestra solo si ambos grupos de productos tienen suficientes clientes
    filas_p = []
    for i_n, nombre_n in enumerate(NIVELES_ALERTA):
        try:
            a_, b_ = p_celda.loc[(i_n, GP_POCOS)], p_celda.loc[(i_n, GP_VARIOS)]
        except KeyError:
            continue
        if a_["count"] >= MIN_GRUPO and b_["count"] >= MIN_GRUPO:
            filas_p.append(dict(nivel=nombre_n, i=i_n, poco=a_["mean"] * 100, vario=b_["mean"] * 100,
                                n_poco=int(a_["count"]), n_vario=int(b_["count"]),
                                c_poco=int(a_["sum"])))
    comparables_p = len(p_resumen) == 2 and (p_resumen["clientes"] >= MIN_GRUPO).all() and len(filas_p) >= 1

    if comparables_p:
        t_poco, t_vario = p_resumen.loc[GP_POCOS, "tasa"], p_resumen.loc[GP_VARIOS, "tasa"]
        st.subheader(f"Con 1 o 2 productos cancela el {t_poco:.1f}%; con 3 o más, el {t_vario:.1f}%")
        st.caption("Y en cada nivel de alerta, tener más productos se asocia con menos cancelación.")

        col_pg, col_pt = st.columns([3, 2], gap="large")
        with col_pg:
            orden_p = [f["nivel"] for f in filas_p][::-1]      # «Sin señales» arriba
            fig = go.Figure()
            for f in filas_p:
                fig.add_shape(type="line", x0=f["vario"], x1=f["poco"], y0=f["nivel"], y1=f["nivel"],
                              line=dict(color=GRIS, width=5), layer="below")
                fig.add_annotation(x=(f["poco"] + f["vario"]) / 2, y=f["nivel"], yshift=24, showarrow=False,
                                   text=f"<b>{f['vario'] - f['poco']:+.0f} puntos</b>".replace("-", "−"),
                                   font=dict(color=TEXTO, size=15))
            fig.add_trace(go.Scatter(
                x=[f["vario"] for f in filas_p], y=[f["nivel"] for f in filas_p], mode="markers+text",
                marker=dict(size=20, color=AZUL), textposition="middle left", cliponaxis=False,
                text=[f"{f['vario']:.0f}%" for f in filas_p], textfont=dict(color=AZUL, size=16),
                customdata=[f["n_vario"] for f in filas_p],
                hovertemplate="%{y}, 3 o más productos<br>Cancelación: %{x:.1f}%<br>Clientes: %{customdata:,}"
                              "<extra></extra>"))
            fig.add_trace(go.Scatter(
                x=[f["poco"] for f in filas_p], y=[f["nivel"] for f in filas_p], mode="markers+text",
                marker=dict(size=20, color=ACENTO), textposition="middle right", cliponaxis=False,
                text=[f"{f['poco']:.0f}%" for f in filas_p], textfont=dict(color=ACENTO, size=16),
                customdata=[f["n_poco"] for f in filas_p],
                hovertemplate="%{y}, 1 a 2 productos<br>Cancelación: %{x:.1f}%<br>Clientes: %{customdata:,}"
                              "<extra></extra>"))
            fig.add_annotation(xref="paper", yref="paper", x=0, y=-0.12, showarrow=False, xanchor="left",
                               text=f"<span style='color:{ACENTO}'>●</span> 1 a 2 productos &nbsp;&nbsp; "
                                    f"<span style='color:{AZUL}'>●</span> 3 o más productos",
                               font=dict(size=14, color="#6B7480"))
            estilo(fig, 90 * len(filas_p) + 120)
            fig.update_layout(margin=dict(l=10, r=20, t=10, b=55))
            fig.update_xaxes(visible=False, range=[-8, 112])
            fig.update_yaxes(title=None, showline=False, ticks="", categoryorder="array", categoryarray=orden_p)
            mostrar(fig)
            nota_p = ["Rojo = 1 a 2 productos; azul = 3 o más."]
            if len(filas_p) < 3:
                nota_p.append(f"Se omiten los niveles de alerta con menos de {MIN_GRUPO} clientes en algún grupo.")
            st.caption(" ".join(nota_p))

        with col_pt:
            difs = [f["poco"] - f["vario"] for f in filas_p]
            st.markdown("**Qué vemos**")
            st.markdown(md(
                f"- **Dato:** {int(p_resumen.loc[GP_POCOS, 'clientes']):,} clientes tienen 1 o 2 productos y "
                f"{int(p_resumen.loc[GP_VARIOS, 'clientes']):,} tienen 3 o más.\n"
                f"- **Observación:** cancela el **{t_poco:.1f}%** de los primeros y el **{t_vario:.1f}%** de los "
                f"segundos: {t_poco - t_vario:.1f} puntos menos.\n"
                f"- **Patrón:** en cada nivel de alerta la cancelación baja entre **{min(difs):.0f}** y "
                f"**{max(difs):.0f} puntos** con más productos, y el efecto es mayor mientras más señales de "
                "alerta tiene el cliente."))

        # Insight: ¿cuándo ofrecer? (clientes activos con 1 o 2 productos según su nivel de alerta)
        act_p = df[(df["Cancelo"] == 0) & (df["Productos"] == GP_POCOS)]
        a1 = int((act_p["Senales"] == 1).sum())
        a2 = int((act_p["Senales"] == 2).sum())
        f1 = next((f for f in filas_p if f["i"] == 1), None)
        f2 = next((f for f in filas_p if f["i"] == 2), None)
        texto_p = (f"**Insight:** hoy hay **{a1:,} clientes activos con 1 señal de alerta y solo 1 o 2 productos**; "
                   f"con 2 señales quedan **{a2:,}**.")
        if f1 and f2:
            texto_p += (f" La razón: con 1 señal cancela el **{f1['poco']:.0f}%** y con 2 señales, el "
                        f"**{f2['poco']:.0f}%**; cuando aparece la segunda señal casi todos ya se fueron. "
                        "**El mejor momento para ofrecer otro producto es la primera señal.**")
        st.info(md(texto_p))
        st.caption("Estos resultados muestran asociación, no causa: quienes tienen más productos pueden ser "
                   "distintos en otros aspectos. Conviene validarlo con un piloto.")
    else:
        st.info("Con estos filtros no hay suficientes clientes en los grupos de productos para compararlos. "
                "Amplíe la selección en la barra lateral.")


# ------------------------------------------------------------------
# Conclusiones y recomendaciones para la gerencia
# (sobre el total del banco, para que sean estables y no dependan de los filtros)
# ------------------------------------------------------------------
with tab_concl:
    n_b, c_b = len(base), int(base["Cancelo"].sum())
    st.caption(f"Cifras calculadas sobre el total del banco ({n_b:,} clientes), sin aplicar los filtros.")

    # --- cifras de apoyo (todas calculadas desde los datos) ---
    pocas_b = base["Total_Trans_Ct"] < 50
    t_pocas, t_muchas = base[pocas_b]["Cancelo"].mean() * 100, base[~pocas_b]["Cancelo"].mean() * 100
    conocidos = base[base["Ingreso"] != "Desconocido"].groupby("Ingreso")["Cancelo"].mean() * 100
    por_edad = base.groupby("Rango_edad", observed=True)["Cancelo"].mean() * 100
    brecha_ing = conocidos.max() - conocidos.min()

    # Alcance de una campaña: llamar al % de clientes con poco uso, elegidos por uso o por perfil
    def alcance(punt):
        orden_ = np.argsort(-punt, kind="stable")
        acum = np.cumsum(base["Cancelo"].values[orden_]) / c_b * 100
        return float(acum[int(pocas_b.sum()) - 1])
    ruido = np.random.RandomState(0).rand(n_b) * 1e-6
    alc_uso = alcance(-base["Total_Trans_Ct"].values + ruido * 1e3)
    alc_perfil = alcance(base.groupby(["Ingreso", "Rango_edad"], observed=True)["Cancelo"]
                         .transform("mean").values + ruido)
    pct_llamar = pocas_b.mean() * 100

    # Inactividad: meses con al menos MIN_GRUPO clientes
    mes_t = tasas(base, "Months_Inactive_12_mon")
    mes_t = mes_t[mes_t["clientes"] >= MIN_GRUPO].set_index("Months_Inactive_12_mon")["tasa"]
    mes_pico = int(mes_t.idxmax())

    # Nivel de alerta: cancelación de cada nivel y parte de las cancelaciones que concentran los de 2 señales
    por_alerta = base.groupby("Senales")["Cancelo"].mean() * 100
    parte_c = base[base["Senales"] == 2]["Cancelo"].sum() / c_b * 100

    # Productos y nivel de alerta
    prod = base.groupby("Productos")["Cancelo"].mean() * 100
    t_p_poco, t_p_vario = prod[GRUPOS_PRODUCTOS[0]], prod["3 a 6 productos"]
    cel = base.groupby(["Senales", "Productos"])["Cancelo"].mean() * 100
    act_ = base[base["Cancelo"] == 0]
    act_1s = int(((act_["Senales"] == 1) & (act_["Productos"] == GRUPOS_PRODUCTOS[0])).sum())
    act_2s = int((act_["Senales"] == 2).sum())

    st.header("Para retener clientes, hay que mirar cómo usan la tarjeta, no quiénes son")
    st.markdown(md(
        f"El banco pierde **{TASA_BANCO:.1f}%** de sus clientes de tarjeta ({c_b:,} de {n_b:,}). "
        "Revisamos dos explicaciones posibles. La demográfica (ingresos y edad) separa muy poco; "
        "la de comportamiento (uso de la tarjeta) separa mucho."))

    cifras = [
        ("Brecha por ingresos", f"{brecha_ing:.1f} pts"),
        ("Brecha por uso de la tarjeta", f"{t_pocas - t_muchas:.1f} pts"),
        ("Cancela: poco uso vs. uso normal", f"{t_pocas:.1f}% vs. {t_muchas:.1f}%"),
        ("Alcance: por uso vs. por perfil", f"{alc_uso:.0f}% vs. {alc_perfil:.0f}%"),
    ]
    for col_k, (etiqueta, valor) in zip(st.columns(4), cifras):
        col_k.caption(etiqueta)
        col_k.markdown(f"### {valor}")
    st.caption("Poco uso = menos de 50 transacciones al año. Alcance = porcentaje de las cancelaciones que se alcanza "
               f"llamando al {pct_llamar:.0f}% de los clientes, elegidos por uso o por ingreso y edad.")

    st.subheader("Qué recomendamos")
    r1, r2 = st.columns(2, gap="large")
    with r1:
        with st.container(border=True):
            st.markdown(md(
                f"#### 1. Contactar primero a quienes usan poco la tarjeta\n"
                f"**Acción:** llamar a los **{act_2s:,} clientes activos con 2 señales** de alerta (pocas "
                "transacciones y uso en caída).\n\n"
                f"**Por qué:** los clientes con 2 señales cancelan el **{por_alerta[2]:.0f}%** y concentran el "
                f"**{parte_c:.0f}%** de las cancelaciones. Elegir a quién llamar por uso alcanza al "
                f"**{alc_uso:.0f}%** de quienes cancelan; elegir por ingreso y edad, solo al "
                f"**{alc_perfil:.0f}%**, casi como llamar al azar."))
        with st.container(border=True):
            st.markdown(md(
                f"#### 2. Activar una alerta temprana de inactividad\n"
                f"**Acción:** contactar al cliente cuando cumple **2 meses** sin usar la tarjeta.\n\n"
                f"**Por qué:** la cancelación sube de **{mes_t.get(1, float('nan')):.1f}%** con 1 mes a "
                f"**{mes_t.get(2, float('nan')):.1f}%** con 2 meses, y llega al máximo "
                f"(**{mes_t[mes_pico]:.1f}%**) con {mes_pico} meses."))
    with r2:
        with st.container(border=True):
            st.markdown(md(
                f"#### 3. Ofrecer otro producto con la primera señal\n"
                f"**Acción:** ofrecer un producto adicional a los **{act_1s:,} clientes activos** con 1 señal "
                "y solo 1 o 2 productos.\n\n"
                f"**Por qué:** con 1 o 2 productos cancela el **{t_p_poco:.1f}%**; con 3 o más, el "
                f"**{t_p_vario:.1f}%**. Con 1 señal la cancelación pasa de "
                f"**{cel[(1, GRUPOS_PRODUCTOS[0])]:.0f}%** a **{cel[(1, '3 a 6 productos')]:.0f}%**. "
                f"Con 2 señales ya cancela el **{cel[(2, GRUPOS_PRODUCTOS[0])]:.0f}%** de quienes tienen pocos "
                "productos: es tarde."))
        with st.container(border=True):
            st.markdown(md(
                f"#### 4. No segmentar por ingreso ni por edad\n"
                f"**Acción:** no usar el perfil del cliente como criterio principal de la campaña.\n\n"
                f"**Por qué:** entre rangos de ingreso la cancelación solo va de **{conocidos.min():.1f}%** a "
                f"**{conocidos.max():.1f}%**, y entre rangos de edad de **{por_edad.min():.1f}%** a "
                f"**{por_edad.max():.1f}%**."))

    st.subheader("Cómo comprobar que funciona")
    st.markdown(md(
        "- **Piloto de 3 meses:** contactar a un grupo de clientes con señales de alerta y dejar un grupo "
        "parecido **sin contactar** como control.\n"
        "- **Qué medir:** la tasa de cancelación de ambos grupos y cuántos clientes del grupo contactado "
        "aceptaron el producto adicional.\n"
        "- **Decisión:** si el grupo contactado cancela claramente menos, ampliar la campaña al resto de "
        "clientes con señales."))
    st.info(
        "**Una advertencia:** estos resultados son asociaciones, no pruebas de causa. Parte de la caída de uso "
        "puede ocurrir porque el cliente ya había decidido irse, y quienes tienen más productos pueden ser "
        "distintos en otros aspectos. Por eso recomendamos el piloto antes de escalar."
    )