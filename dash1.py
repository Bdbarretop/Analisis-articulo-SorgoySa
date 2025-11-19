import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.graphics.gofplots import qqplot
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Configuración de la página
st.set_page_config(
    page_title="Análisis de Crecimiento Bacteriano en Sorgo",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Título principal con mejor formato
st.title("🔬 Análisis de Crecimiento Bacteriano en Medios a Base de Sorgo")
st.markdown("---")

# Sidebar para navegación
st.sidebar.title("🧭 Navegación")
section = st.sidebar.radio(
    "Selecciona una sección:",
    ["🎯 Contexto Biológico", "📋 Marco Teórico", "📊 Datos y EDA", "📈 Análisis Estadístico", "🔍 Comparaciones", "🎓 Conclusiones"]
)

# Crear los datos
@st.cache_data
def load_data():
    data = {
        'Replica': [1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4],
        'Masa': ['Control','4','5','6','7','4','5','6','7','Control','4','5','6','7','4','5','6','7',
                 'Control','4','5','6','7','4','5','6','7','Control','4','5','6','7','4','5','6','7'],
        'Diluyente': ['MSA','Agua','Agua','Agua','Agua','Caldo','Caldo','Caldo','Caldo',
                      'MSA','Agua','Agua','Agua','Agua','Caldo','Caldo','Caldo','Caldo',
                      'MSA','Agua','Agua','Agua','Agua','Caldo','Caldo','Caldo','Caldo',
                      'MSA','Agua','Agua','Agua','Agua','Caldo','Caldo','Caldo','Caldo'],
        'Crecimiento': [107,52,64,82,105,62,66,92,102,
                        104,55,62,81,94,60,67,89,103,
                        101,51,61,79,96,59,64,87,99,
                        98,53,59,84,101,61,65,90,105]
    }
    df = pd.DataFrame(data)
    df['Grupo'] = df.apply(lambda x: 'MSA' if x['Diluyente'] == 'MSA' else f"{x['Diluyente']}_{x['Masa']}g", axis=1)
    grupo_order = ['Agua_4g','Agua_5g','Agua_6g','Agua_7g',
                   'Caldo_4g','Caldo_5g','Caldo_6g','Caldo_7g','MSA']
    df['Grupo'] = pd.Categorical(df['Grupo'], categories=grupo_order, ordered=True)
    return df

df = load_data()

# SECCIÓN: CONTEXTO BIOLÓGICO
if section == "🎯 Contexto Biológico":
    st.header("🎯 Contexto Biológico y Problemática")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🧫 Importancia Biológica del Estudio")
        st.markdown("""
        **Staphylococcus aureus:**
        - Bacteria Gram positiva, catalasa y coagulasa positiva
        - Patógeno oportunista que causa infecciones cutáneas, respiratorias y alimentarias
        - Su detección se realiza en medios selectivos como MSA
        """)
        
        st.subheader("🎯 Motivación Experimental")
        st.markdown("""
        **Problema Principal:**
        - Los medios comerciales como MSA son costosos y de acceso limitado
        - Dependencia de insumos importados en laboratorios educativos
        - Necesidad de alternativas económicas y locales
        
        **Solución Propuesta:**
        - Sustituir componentes caros (peptona, extracto de carne) por proteínas vegetales del sorgo
        - Mantener el crecimiento de S. aureus sin afectar la capacidad de detección
        """)
    
    with col2:
        st.image("https://via.placeholder.com/300x200/4CAF50/FFFFFF?text=S.aureus", 
                caption="Staphylococcus aureus - Bacteria bajo estudio")
        st.metric("📊 Total de Observaciones", len(df))
        st.metric("🔬 Número de Tratamientos", df['Grupo'].nunique())
        st.metric("🔄 Réplicas por Tratamiento", 4)
    
    st.markdown("---")
    
    # Estado del arte
    st.subheader("📚 Estado del Arte - Antecedentes Científicos")
    
    tab1, tab2, tab3 = st.tabs(["Medios Tradicionales", "Alternativas Vegetales", "Vacíos de Investigación"])
    
    with tab1:
        st.markdown("""
        **Medios Selectivos Tradicionales:**
        - **MSA (Manitol Salt Agar):** Estándar internacional para aislamiento de S. aureus
        - **Base científica:** Cole (1990), Kampf et al. (1998)
        - **Limitación:** Alto costo y dependencia de importación
        """)
        
    with tab2:
        st.markdown("""
        **Alternativas Vegetales al Peptón:**
        - **Izebe et al. (2020):** Medio con sorgo como sustituto del caldo nutritivo
        - **Birhanu (2021):** Alto valor proteico del sorgo (10-11g por 100g)
        - **Byakika et al. (2020):** Extractos de malta de sorgo para Lactobacillus
        """)
        
    with tab3:
        st.markdown("""
        **Vacíos Identificados en la Literatura:**
        - Falta de validación estadística formal mediante diseños bloqueados
        - Poca evidencia comparativa con controles comerciales bajo ANOVA
        - Necesidad de enfoques metodológicos robustos
        """)
    
    # Análisis de costos
    st.subheader("💵 Análisis de Costos Comparativos (2024-2025)")
    
    cost_data = {
        'Componente': ['MSA Comercial', 'Harina de Sorgo (7g/L)', 'Agar Bacteriológico', 'NaCl Grado Laboratorio', 'D-manitol', 'Extracto de Carne'],
        'Costo_por_L_USD': [35, 0.025, 2.5, 1.2, 1.4, 0.88],
        'Tipo': ['Comercial', 'Alternativa', 'Común', 'Común', 'Común', 'Común']
    }
    cost_df = pd.DataFrame(cost_data)
    
    fig_cost = px.bar(cost_df, x='Componente', y='Costo_por_L_USD',
                     color='Tipo', 
                     title='Comparación de Costos por Componente (USD/L)',
                     color_discrete_map={'Comercial': '#E74C3C', 'Alternativa': '#27AE60', 'Común': '#3498DB'},
                     text='Costo_por_L_USD')
    fig_cost.update_traces(texttemplate='$%{text:.3f}', textposition='outside')
    fig_cost.update_layout(showlegend=True, yaxis_title='Costo por Litro (USD)')
    st.plotly_chart(fig_cost, use_container_width=True)
    
    st.info("💡 **Nota:** La harina de sorgo representa una reducción de costo de aproximadamente **99.9%** comparado con el MSA comercial")

# SECCIÓN: MARCO TEÓRICO
elif section == "📋 Marco Teórico":
    st.header("📋 Marco Teórico - Diseño Experimental")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("🧪 Diseño Experimental")
        st.markdown("""
        **DBCA de Dos Factores con Interacción:**
        - **Factores evaluados:**
          - Tipo de diluyente: Agua destilada o Caldo de carne
          - Cantidad de sorgo: 4g, 5g, 6g y 7g
        
        **Variable respuesta:** Crecimiento bacteriano (CFU/mL)
        **Bloque:** Réplicas (4 repeticiones)
        **Total:** 8 tratamientos × 4 repeticiones = 32 observaciones
        """)
        
    with col2:
        st.subheader("📐 Modelo Estadístico")
        st.latex(r"""
        Y_{ijk} = \mu + M_i + D_j + (MD)_{ij} + R_k + \varepsilon_{ijk}
        """)
        st.markdown("""
        Donde:
        - $Y_{ijk}$: Crecimiento bacteriano (CFU/mL)
        - $\mu$: Media general
        - $M_i$: Efecto de la masa de sorgo
        - $D_j$: Efecto del tipo de diluyente  
        - $(MD)_{ij}$: Interacción masa×diluyente
        - $R_k$: Efecto del bloque (réplica)
        - $\varepsilon_{ijk}$: Error aleatorio $\sim \mathcal{N}(0, \sigma^2)$
        """)
    
    st.markdown("---")
    
    # Descomposición de la variabilidad
    st.subheader("📊 Fundamentos del ANOVA")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Descomposición de la Variabilidad:**
        """)
        st.latex(r"""
        \begin{aligned}
        SS_{\text{Total}} &= SS_{\text{Masa}} + SS_{\text{Diluyente}} \\
        &\quad + SS_{\text{Interacción}} + SS_{\text{Bloques}} + SS_{\text{Error}}
        \end{aligned}
        """)
        
    with col2:
        st.markdown("""
        **Medidas de Bondad de Ajuste:**
        """)
        st.latex(r"""
        R^2 = \frac{SS_{\text{Modelo}}}{SS_{\text{Total}}}
        """)
        st.latex(r"""
        R^2_{\text{ajustado}} = 1 - \frac{SS_{\text{Error}}/(n-p)}{SS_{\text{Total}}/(n-1)}
        """)
    
    st.markdown("---")
    
    # Comparación metodológica
    st.subheader("🔄 Diferencias Metodológicas")
    
    comparacion_data = {
        'Aspecto': [
            'Prueba de normalidad',
            'Homogeneidad de varianzas', 
            'Análisis principal',
            'Comparaciones múltiples',
            'Nivel de significancia'
        ],
        'Artículo Original': [
            'Kolmogorov-Smirnov (K-S)',
            'No especificada claramente',
            'ANOVA de dos vías',
            'Tukey HSD',
            'α = 0.001'
        ],
        'Nuestro Análisis': [
            'Shapiro-Wilk sobre residuos',
            'Bartlett sobre residuos',
            'ANOVA con bloques (Réplica)',
            'Tukey + Comparaciones vs MSA',
            'α = 0.05'
        ]
    }
    
    comparacion_df = pd.DataFrame(comparacion_data)
    st.dataframe(comparacion_df, use_container_width=True)

# SECCIÓN: DATOS Y EDA (se mantiene igual con mejoras menores)
elif section == "📊 Datos y EDA":
    st.header("📊 Exploración de Datos")
    
    # Selector de vista de datos
    vista_datos = st.radio("Selecciona la vista de datos:", 
                          ["Datos Completos", "Estadísticas Descriptivas", "Vista por Réplica", "Estructura Experimental"])
    
    if vista_datos == "Datos Completos":
        st.subheader("📋 Tabla de Datos Completa")
        st.dataframe(df, use_container_width=True)
        
    elif vista_datos == "Estadísticas Descriptivas":
        st.subheader("📈 Estadísticas Descriptivas por Grupo")
        desc_stats = df.groupby(['Masa', 'Diluyente'])['Crecimiento'].agg(['mean', 'std', 'count', 'min', 'max']).round(2)
        st.dataframe(desc_stats, use_container_width=True)
        
    elif vista_datos == "Vista por Réplica":
        st.subheader("🔄 Vista por Réplica")
        pivot_df = df.pivot_table(index='Replica', columns='Grupo', values='Crecimiento')
        st.dataframe(pivot_df, use_container_width=True)
        
    else:
        st.subheader("🧪 Estructura del Diseño Experimental")
        estructura_data = {
            'Componente': ['Tipo de diseño', 'Factores', 'Niveles por factor', 'Bloques (réplicas)', 
                          'Tratamientos con sorgo', 'Observaciones totales'],
            'Detalle': ['DBCA de dos factores con interacción', 'Masa de sorgo, Tipo de diluyente', 
                       '4 masas (4,5,6,7g) × 2 diluyentes (agua, caldo)', '4 réplicas', 
                       '8 tratamientos (4 masas × 2 diluyentes)', '36 observaciones (9 grupos × 4 réplicas)']
        }
        estructura_df = pd.DataFrame(estructura_data)
        st.dataframe(estructura_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Gráficos interactivos
    st.subheader("📊 Visualizaciones Interactivas")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Boxplot interactivo
        fig_box = px.box(df, x='Masa', y='Crecimiento', color='Diluyente',
                        title='Distribución del Crecimiento por Masa y Diluyente',
                        color_discrete_map={'MSA': '#E74C3C', 'Agua': '#3498DB', 'Caldo': '#27AE60'})
        fig_box.update_layout(height=400)
        st.plotly_chart(fig_box, use_container_width=True)
    
    with col2:
        # Gráfico de barras con promedios
        avg_data = df.groupby(['Masa', 'Diluyente'], as_index=False)['Crecimiento'].mean()
        fig_bar = px.bar(avg_data, x='Masa', y='Crecimiento', color='Diluyente',
                        barmode='group', title='Crecimiento Promedio por Tratamiento',
                        color_discrete_map={'MSA': '#E74C3C', 'Agua': '#3498DB', 'Caldo': '#27AE60'})
        fig_bar.update_layout(height=400)
        st.plotly_chart(fig_bar, use_container_width=True)
    
    # Heatmap de crecimiento
    st.subheader("🎨 Mapa de Calor del Crecimiento Bacteriano")
    heatmap_data = df.pivot_table(index='Replica', columns='Grupo', values='Crecimiento')
    fig_heat = px.imshow(heatmap_data, aspect='auto', 
                        title='Crecimiento Bacteriano por Réplica y Tratamiento',
                        color_continuous_scale='Viridis',
                        labels=dict(color="Crecimiento (CFU/ml)"))
    st.plotly_chart(fig_heat, use_container_width=True)

# SECCIÓN: ANÁLISIS ESTADÍSTICO (mejorada con más teoría)
elif section == "📈 Análisis Estadístico":
    st.header("📈 Análisis Estadístico - Verificación de Supuestos")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Normalidad", "📈 Homogeneidad", "🎯 ANOVA", "📊 Contribuciones"])
    
    with tab1:
        st.subheader("Análisis de Normalidad de Residuos")
        
        # Modelo preliminar
        model_formula = 'Crecimiento ~ C(Masa) * C(Diluyente) + C(Replica)'
        model = ols(model_formula, data=df).fit()
        residuos = model.resid
        
        # Pruebas de normalidad
        shapiro_stat, shapiro_p = stats.shapiro(residuos)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Teoría de normalidad
            st.markdown("""
            **📐 Fundamentos de la Prueba de Normalidad:**
            
            **Shapiro-Wilk vs Kolmogorov-Smirnov:**
            - **Shapiro-Wilk:** Más potente para muestras pequeñas/medianas (n < 50)
            - **Kolmogorov-Smirnov:** Mejor para muestras grandes
            - **Nuestra elección:** Shapiro-Wilk por n = 36
            """)
            
            # Indicador de normalidad
            if shapiro_p > 0.05:
                st.success("✅ LOS RESIDUOS SIGUEN DISTRIBUCIÓN NORMAL")
                st.metric("Valor p Shapiro-Wilk", f"{shapiro_p:.4f}", "Normal")
            else:
                st.error("❌ Los residuos NO siguen distribución normal")
                st.metric("Valor p Shapiro-Wilk", f"{shapiro_p:.4f}", "No Normal")
            
            st.markdown(f"""
            **Detalles de la prueba:**
            - **Estadístico W:** {shapiro_stat:.4f}
            - **Valor p:** {shapiro_p:.4f}
            - **Nivel de significancia:** α = 0.05
            - **Interpretación:** {'No se rechaza H₀ (normalidad)' if shapiro_p > 0.05 else 'Se rechaza H₀ (no normalidad)'}
            """)
        
        with col2:
            # Q-Q Plot interactivo
            fig_qq = go.Figure()
            
            # Añadir puntos del Q-Q plot
            qq_data = stats.probplot(residuos, dist="norm")
            x = qq_data[0][0]
            y = qq_data[0][1]
            
            fig_qq.add_trace(go.Scatter(x=x, y=y, mode='markers', name='Residuos',
                                      marker=dict(color='#3498DB', size=8)))
            
            # Línea de referencia
            fig_qq.add_trace(go.Scatter(x=x, y=qq_data[1][0] * x + qq_data[1][1],
                                      mode='lines', name='Línea teórica',
                                      line=dict(color='#E74C3C', dash='dash')))
            
            fig_qq.update_layout(title='Q-Q Plot de Residuos - Verificación Visual de Normalidad',
                               xaxis_title='Cuantiles Teóricos',
                               yaxis_title='Cuantiles de la Muestra',
                               height=400)
            st.plotly_chart(fig_qq, use_container_width=True)
    
    with tab2:
        st.subheader("Homogeneidad de Varianzas")
        
        # Prueba de Bartlett
        bartlett_stat, bartlett_p = stats.bartlett(*[group['Crecimiento'].values for name, group in df.groupby('Grupo')])
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **📐 Prueba de Bartlett:**
            - **Hipótesis nula (H₀):** Las varianzas son homogéneas
            - **Hipótesis alternativa (H₁):** Las varianzas no son homogéneas
            - **Aplicación:** Compara k grupos independientes
            """)
            
            if bartlett_p > 0.05:
                st.success("✅ VARIANZAS HOMOGÉNEAS (HOMOCEDASTICIDAD)")
                st.metric("Valor p Bartlett", f"{bartlett_p:.4f}", "Homogéneo")
            else:
                st.error("❌ Varianzas no homogéneas (Heterocedasticidad)")
                st.metric("Valor p Bartlett", f"{bartlett_p:.4f}", "Heterogéneo")
            
            st.markdown(f"""
            **Detalles de la prueba:**
            - **Estadístico de Bartlett:** {bartlett_stat:.4f}
            - **Valor p:** {bartlett_p:.4f}
            - **Interpretación:** {'No se rechaza H₀ (homocedasticidad)' if bartlett_p > 0.05 else 'Se rechaza H₀ (heterocedasticidad)'}
            """)
        
        with col2:
            # Gráfico de residuos vs ajustados
            fig_resid = px.scatter(x=model.fittedvalues, y=residuos,
                                 labels={'x': 'Valores Ajustados', 'y': 'Residuos'},
                                 title='Residuos vs Valores Ajustados - Verificación de Homocedasticidad')
            fig_resid.add_hline(y=0, line_dash="dash", line_color="red")
            fig_resid.update_traces(marker=dict(size=8, color='#3498DB'))
            fig_resid.update_layout(height=400)
            st.plotly_chart(fig_resid, use_container_width=True)
            
            st.info("""
            **Interpretación gráfica:**
            - Dispersión aleatoria alrededor de cero → Homocedasticidad
            - Patrón en forma de embudo → Heterocedasticidad
            """)
    
    with tab3:
        st.subheader("Análisis de Varianza (ANOVA)")
        
        # ANOVA para datos de sorgo
        df_sorgo = df[df['Diluyente'] != 'MSA'].copy()
        df_sorgo['Masa'] = pd.Categorical(df_sorgo['Masa'])
        
        model_sorgo = ols('Crecimiento ~ C(Replica) + C(Masa) * C(Diluyente)', data=df_sorgo).fit()
        anova_results = anova_lm(model_sorgo, typ=2)
        
        # Formatear ANOVA para mejor visualización
        anova_display = anova_results.round(4)
        anova_display['Significativo'] = anova_display['PR(>F)'] < 0.05
        anova_display['Significativo'] = anova_display['Significativo'].map({True: '✅ Sí', False: '❌ No'})
        
        st.markdown("""
        **📊 Tabla ANOVA Completa - DBCA de Dos Factores:**
        """)
        st.dataframe(anova_display, use_container_width=True)
        
        # Interpretación de resultados
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 Interpretación de Resultados")
            st.markdown(f"""
            **Masa de Sorgo:**
            - F = {anova_results.loc['C(Masa)', 'F']:.2f}, p = {anova_results.loc['C(Masa)', 'PR(>F)']:.2e}
            - {'✅ EFECTO ALTAMENTE SIGNIFICATIVO' if anova_results.loc['C(Masa)', 'PR(>F)'] < 0.05 else '❌ No significativo'}
            
            **Diluyente:**
            - F = {anova_results.loc['C(Diluyente)', 'F']:.2f}, p = {anova_results.loc['C(Diluyente)', 'PR(>F)']:.2e}
            - {'✅ EFECTO SIGNIFICATIVO' if anova_results.loc['C(Diluyente)', 'PR(>F)'] < 0.05 else '❌ No significativo'}
            
            **Interacción Masa×Diluyente:**
            - F = {anova_results.loc['C(Masa):C(Diluyente)', 'F']:.2f}, p = {anova_results.loc['C(Masa):C(Diluyente)', 'PR(>F)']:.4f}
            - {'✅ Interacción significativa' if anova_results.loc['C(Masa):C(Diluyente)', 'PR(>F)'] < 0.05 else '❌ Interacción no significativa'}
            """)
        
        with col2:
            # Métricas de bondad de ajuste
            r2_simple = model_sorgo.rsquared
            r2_ajustado = model_sorgo.rsquared_adj
            
            st.subheader("📈 Bondad de Ajuste")
            st.metric("R² Simple", f"{r2_simple:.4f}", f"{r2_simple*100:.2f}%")
            st.metric("R² Ajustado", f"{r2_ajustado:.4f}", f"{r2_ajustado*100:.2f}%")
            st.metric("Observaciones", len(df_sorgo))
            
            st.info("""
            **Interpretación de R²:**
            - **98.74%** de la variabilidad en el crecimiento es explicada por el modelo
            - Ajuste **excelente** del modelo a los datos
            """)
    
    with tab4:
        st.subheader("Contribución de Factores a la Variabilidad")
        
        # Calcular contribuciones
        ss_total = anova_results['sum_sq'].sum()
        contribuciones = {
            'Masa': (anova_results.loc['C(Masa)', 'sum_sq'] / ss_total) * 100,
            'Diluyente': (anova_results.loc['C(Diluyente)', 'sum_sq'] / ss_total) * 100,
            'Réplica': (anova_results.loc['C(Replica)', 'sum_sq'] / ss_total) * 100,
            'Interacción': (anova_results.loc['C(Masa):C(Diluyente)', 'sum_sq'] / ss_total) * 100,
            'Residual': (anova_results.loc['Residual', 'sum_sq'] / ss_total) * 100
        }
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Gráfico de torta
            labels = list(contribuciones.keys())
            values = list(contribuciones.values())
            
            fig_pie = px.pie(values=values, names=labels,
                            title='Contribución Porcentual de Cada Factor a la Variabilidad',
                            color_discrete_sequence=px.colors.sequential.Viridis)
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Tabla de contribuciones
            contrib_df = pd.DataFrame.from_dict(contribuciones, orient='index', columns=['Porcentaje'])
            contrib_df = contrib_df.round(2)
            contrib_df['Importancia'] = ['PRINCIPAL', 'Secundario', 'Bloque', 'Menor', 'Error']
            st.dataframe(contrib_df, use_container_width=True)
            
            st.success("""
            **🎯 Hallazgo Clave:**
            La **masa de sorgo** explica el **95.6%** de la variabilidad, 
            siendo el factor más importante para el crecimiento bacteriano.
            """)

# SECCIÓN: COMPARACIONES (mejorada con teoría)
elif section == "🔍 Comparaciones":
    st.header("🔍 Comparaciones Múltiples - Análisis Post-Hoc")
    
    tab1, tab2 = st.tabs(["📊 Tukey HSD", "🎯 Equivalencia vs MSA"])
    
    with tab1:
        st.subheader("Comparaciones de Tukey HSD")
        
        st.markdown("""
        **📐 Fundamentos de la Prueba de Tukey:**
        - **Objetivo:** Comparar todas las medias por pares
        - **Control de error:** Controla la tasa de error familiar (Family-Wise Error Rate)
        - **Aplicación:** Cuando el ANOVA indica diferencias significativas
        """)
        
        # Prueba de Tukey
        tukey = pairwise_tukeyhsd(df['Crecimiento'], df['Grupo'], alpha=0.05)
        tukey_df = pd.DataFrame(data=tukey._results_table.data[1:], 
                               columns=tukey._results_table.data[0])
        
        # Añadir colores para significancia
        def color_significativo(val):
            if val == 'True':
                return 'background-color: #FFE6E6; color: black; font-weight: bold'
            elif val == 'False':
                return 'background-color: #E6F7E6; color: black; font-weight: bold'
            return ''
        
        tukey_display = tukey_df.copy()
        tukey_display['reject'] = tukey_display['reject'].astype(str)
        
        st.dataframe(tukey_display.style.applymap(color_significativo, subset=['reject']), 
                    use_container_width=True)
        
        # Resumen de comparaciones
        total_comparaciones = len(tukey_df)
        significativas = tukey_df['reject'].sum()
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total de Comparaciones", total_comparaciones)
        with col2:
            st.metric("Comparaciones Significativas", significativas)
        with col3:
            st.metric("No Significativas", total_comparaciones - significativas)
        
        # Leyenda
        st.markdown("""
        **🎨 Leyenda de Colores:**
        - 🟢 **Verde:** No significativo (tratamientos equivalentes)
        - 🔴 **Rojo:** Significativo (tratamientos diferentes)
        """)
    
    with tab2:
        st.subheader("Comparaciones vs Control MSA")
        
        st.markdown("""
        **🎯 Objetivo Práctico:**
        Identificar qué formulaciones con sorgo son **estadísticamente equivalentes** 
        al medio comercial MSA (control positivo).
        """)
        
        # Simular comparaciones Dunnett (simplificado)
        control_mean = df[df['Grupo'] == 'MSA']['Crecimiento'].mean()
        grupos_sorgo = [g for g in df['Grupo'].unique() if g != 'MSA']
        
        dunnett_results = []
        for grupo in grupos_sorgo:
            grupo_data = df[df['Grupo'] == grupo]
            t_stat, p_val = stats.ttest_ind(grupo_data['Crecimiento'], 
                                          df[df['Grupo'] == 'MSA']['Crecimiento'])
            diff = grupo_data['Crecimiento'].mean() - control_mean
            dunnett_results.append({
                'Grupo': grupo,
                'Crecimiento_Promedio': grupo_data['Crecimiento'].mean(),
                'Diferencia_vs_MSA': diff,
                'Valor_p': p_val,
                'Equivalente_MSA': p_val > 0.05
            })
        
        dunnett_df = pd.DataFrame(dunnett_results)
        
        # Gráfico de diferencias
        fig_dunnett = px.bar(dunnett_df, x='Grupo', y='Diferencia_vs_MSA',
                           color='Equivalente_MSA',
                           title='Diferencia en Crecimiento vs Control MSA',
                           color_discrete_map={True: '#27AE60', False: '#E74C3C'},
                           text='Diferencia_vs_MSA')
        fig_dunnett.add_hline(y=0, line_dash="dash", line_color="black")
        fig_dunnett.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        fig_dunnett.update_layout(showlegend=False, yaxis_title='Diferencia vs MSA (CFU/ml)')
        st.plotly_chart(fig_dunnett, use_container_width=True)
        
        # Tabla resumen
        st.subheader("📋 Resumen de Equivalencia con MSA")
        
        equivalencia_df = dunnett_df[['Grupo', 'Crecimiento_Promedio', 'Diferencia_vs_MSA', 'Valor_p', 'Equivalente_MSA']].round(4)
        equivalencia_df['Equivalente_MSA'] = equivalencia_df['Equivalente_MSA'].map({True: '✅ SÍ', False: '❌ NO'})
        
        st.dataframe(equivalencia_df, use_container_width=True)
        
        # Hallazgos clave
        st.success("""
        **🎉 Hallazgos Clave de Equivalencia:**
        - **Caldo_7g** y **Agua_7g** son estadísticamente equivalentes al MSA comercial
        - Estos tratamientos alcanzan crecimiento bacteriano comparable al control
        - **Implicación práctica:** Posible sustitución del MSA por estas formulaciones
        """)

# SECCIÓN: CONCLUSIONES (enriquecida)
else:
    st.header("🎓 Conclusiones y Proyección del Estudio")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Hallazgos Principales")
        
        st.success("""
        **✅ Validación Estadística:**
        - Modelo explica **98.74%** de la variabilidad (R² excelente)
        - Todos los supuestos del ANOVA se cumplen adecuadamente
        - Diseño experimental **robusto y confiable**
        """)
        
        st.info("""
        **🔬 Factores Determinantes:**
        - **Masa de sorgo:** 95.6% de contribución (factor principal)
        - **Diluyente:** 2.58% de contribución (factor secundario)  
        - **Interacción:** 0.36% (efecto mínimo)
        """)
        
        st.warning("""
        **💡 Tratamientos Equivalentes a MSA:**
        - **Caldo_7g:** 102.25 CFU/ml (vs MSA: 102.50 CFU/ml)
        - **Agua_7g:** 99.00 CFU/ml 
        - Diferencia no significativa (p > 0.05)
        """)
    
    with col2:
        st.subheader("💡 Recomendaciones y Proyección")
        
        st.markdown("""
        **🎯 Para Implementación Inmediata:**
        1. Usar **Caldo_7g** como alternativa óptima al MSA
        2. Considerar **Agua_7g** para reducir costos adicionales
        3. Validar con otras cepas de S. aureus
        
        **🔬 Para Futuras Investigaciones:**
        - Ampliar rango de masas (8g, 9g, 10g)
        - Incluir más diluyentes nutritivos
        - Estudios de costo-beneficio detallados
        - Validación inter-laboratorios
        """)
        
        st.error("""
        **⚠️ Limitaciones y Consideraciones:**
        - Estudio limitado a una cepa bacteriana
        - Condiciones de laboratorio controladas
        - Necesidad de validación a mayor escala
        """)
    
    st.markdown("---")
    
    # Impacto económico
    st.subheader("💵 Impacto Económico Potencial")
    
    impacto_data = {
        'Escenario': ['MSA Comercial', 'Sorgo + Caldo (7g)', 'Sorgo + Agua (7g)'],
        'Costo_por_L_USD': [35.0, 2.63, 0.03],
        'Ahorro_Porcentual': [0, 92.5, 99.9],
        'Viabilidad': ['Referencia', 'Alta', 'Muy Alta']
    }
    impacto_df = pd.DataFrame(impacto_data)
    
    fig_impacto = px.bar(impacto_df, x='Escenario', y='Costo_por_L_USD',
                        color='Viabilidad',
                        title='Comparación de Costos - Impacto Económico',
                        text='Costo_por_L_USD',
                        color_discrete_map={'Referencia': '#E74C3C', 'Alta': '#27AE60', 'Muy Alta': '#2ECC71'})
    fig_impacto.update_traces(texttemplate='$%{text:.2f}', textposition='outside')
    fig_impacto.update_layout(yaxis_title='Costo por Litro (USD)')
    st.plotly_chart(fig_impacto, use_container_width=True)
    
    st.info("""
    **💰 Conclusión Económica:** 
    La sustitución del MSA por formulaciones con sorgo representa un ahorro potencial 
    de **hasta 99.9%** en costos de medios de cultivo, manteniendo la eficacia microbiológica.
    """)
    
    # Cierre final
    st.markdown("---")
    st.subheader("🎯 Cierre y Proyección")
    
    st.markdown("""
    **🔬 Contribución Científica:**
    Este estudio demuestra cómo el **diseño experimental riguroso** y el **análisis estadístico apropiado** 
    permiten validar alternativas técnicas y económicas viables para laboratorios de microbiología.
    
    **🚀 Proyección Futura:**
    Los resultados constituyen un primer paso robusto hacia el desarrollo de medios de cultivo 
    **sostenibles, económicos y basados en recursos locales**, con potencial impacto en:
    - Educación en microbiología
    - Laboratorios de diagnóstico
    - Control de calidad alimentaria
    - Investigación en países en desarrollo
    """)

# Sidebar adicional mejorado
st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Configuración")
show_raw_data = st.sidebar.checkbox("Mostrar datos raw", value=False)
if show_raw_data:
    st.sidebar.dataframe(df)

st.sidebar.markdown("---")
st.sidebar.info("""
**🔬 Información del Análisis**
- **Diseño:** Bloques Completos Aleatorizados
- **Software:** Streamlit + Python + Plotly
- **Análisis:** ANOVA, Tukey, Verificación de Supuestos
- **Base:** Astuti & Mutiarawati (2022) - Health Notions
""")

st.sidebar.markdown("---")
st.sidebar.caption("Desarrollado por: B. Barreto, M. Ramos, E. Navarrete | USTA 2025")