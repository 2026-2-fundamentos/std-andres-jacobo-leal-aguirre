import pandas as pd


def pregunta_01() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Una cadena de suministros de oficina vende mucho, pero la gerencia
    sospecha que parte de esas ventas no deja utilidad. El archivo
    `data/superstore_orders.csv.gz` tiene una fila por línea de pedido, con
    el número de pedido (`Order ID`), las ventas (`Sales`), la utilidad
    (`Profit`), el descuento aplicado (`Discount`, como proporción), el
    segmento del cliente (`Customer Segment`) y la categoría del producto
    (`Product Category`). Una utilidad negativa significa que la línea se
    vendió con pérdida.

    Use estas definiciones:

    - Margen (`profit_margin`): utilidad sobre ventas.
    - Línea con pérdida: una línea cuya utilidad es negativa.
    - `loss_line_rate`: la proporción de líneas con pérdida.
    - `lost_profit`: la suma de las pérdidas de las líneas con pérdida,
      escrita como número positivo.
    - Rango de descuento (`discount_band`): `0%` si no hubo descuento,
      `1%-5%` si fue mayor que 0 y hasta 5 %, `6%-10%` si fue mayor que 5 % y
      hasta 10 %, y `más de 10%` en otro caso.

    Genere tres archivos en `submission/`, sin el índice de Pandas y con las
    columnas en el orden indicado:

    1. `profitability_summary.csv`, con una sola fila: `lines` (cantidad de
       líneas), `orders` (pedidos distintos), `sales`, `profit`,
       `profit_margin`, `loss_lines` (cantidad de líneas con pérdida),
       `loss_line_rate` y `lost_profit`.

    2. `discount_summary.csv`, con una fila por rango de descuento, en el
       orden en que se definieron arriba: `discount_band`, `lines`, `sales`,
       `profit`, `profit_margin`, `loss_line_rate` y `lost_profit`.

    3. `priority_segments.csv`, con los cinco segmentos segmento–categoría
       que más utilidad pierden: `Customer Segment`, `Product Category`,
       `lines`, `sales`, `profit`, `profit_margin` y `lost_profit`. Considere
       solamente segmentos con al menos 100 líneas y ordénelos por
       `lost_profit` de mayor a menor.

    La función también debe retornar las tres tablas, en el mismo orden.

    Ejemplo del formato de `discount_summary.csv`:

        discount_band,lines,sales,profit,profit_margin,loss_line_rate,...
        0%,166,170539.05,29472.3789,0.1728,0.488,...
        ...
    """

    from pathlib import Path

    activity_dir = Path(__file__).resolve().parents[1]
    df = pd.read_csv(
        activity_dir / "data" / "superstore_orders.csv.gz",
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
    )
    df["is_loss"] = df["Profit"] < 0
    df["loss"] = df["Profit"].where(df["is_loss"], 0).abs()
    measures = ["Sales", "Profit", "Order ID", "is_loss", "loss"]

    def summarize(group):
        sales = group["Sales"].sum()
        profit = group["Profit"].sum()
        return pd.Series(
            {
                "lines": len(group),
                "orders": group["Order ID"].nunique(),
                "sales": round(sales, 4),
                "profit": round(profit, 4),
                "profit_margin": round(profit / sales, 4),
                "loss_lines": int(group["is_loss"].sum()),
                "loss_line_rate": round(group["is_loss"].mean(), 4),
                "lost_profit": round(group["loss"].sum(), 4),
            }
        )

    summary = summarize(df).to_frame().T
    summary[["lines", "orders", "loss_lines"]] = summary[
        ["lines", "orders", "loss_lines"]
    ].astype(int)

    bands = ["0%", "1%-5%", "6%-10%", "más de 10%"]
    discount = df["Discount"].round(4)
    df["discount_band"] = pd.Categorical(
        pd.Series(bands[3], index=df.index)
        .mask(discount <= 0.10, bands[2])
        .mask(discount <= 0.05, bands[1])
        .mask(discount == 0, bands[0]),
        categories=bands,
        ordered=True,
    )
    discounts = (
        df.groupby("discount_band", observed=True)[measures]
        .apply(summarize)
        .reset_index()[
            [
                "discount_band",
                "lines",
                "sales",
                "profit",
                "profit_margin",
                "loss_line_rate",
                "lost_profit",
            ]
        ]
    )
    discounts["lines"] = discounts["lines"].astype(int)

    keys = ["Customer Segment", "Product Category"]
    segments = df.groupby(keys)[measures].apply(summarize).reset_index()
    segments["lines"] = segments["lines"].astype(int)
    segments = (
        segments[segments["lines"] >= 100]
        .sort_values("lost_profit", ascending=False)
        .head(5)[keys + ["lines", "sales", "profit", "profit_margin", "lost_profit"]]
        .reset_index(drop=True)
    )

    submission_dir = activity_dir / "submission"
    submission_dir.mkdir(exist_ok=True)
    summary.to_csv(submission_dir / "profitability_summary.csv", index=False)
    discounts.to_csv(submission_dir / "discount_summary.csv", index=False)
    segments.to_csv(submission_dir / "priority_segments.csv", index=False)

    return summary, discounts, segments
