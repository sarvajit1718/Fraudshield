
import math

import networkx as nx
import plotly.graph_objects as go
import streamlit as st

from services.api_client import APIError, get_network


def create_network_figure(graph_data: dict) -> go.Figure:
    graph = nx.DiGraph()

    for node in graph_data.get("nodes", []):
        graph.add_node(node["id"], node_type=node["type"])

    for edge in graph_data.get("edges", []):
        graph.add_edge(edge["source"], edge["target"], **edge)

    if not graph.nodes:
        return go.Figure()

    count = len(graph.nodes)
    investigated = [
        n for n, d in graph.nodes(data=True)
        if d.get("node_type") == "investigated"
    ]

    if count == 1:
        positions = {next(iter(graph.nodes)): (0, 0)}
    elif len(investigated) == 1:
        hub = investigated[0]
        connected = [n for n in graph.nodes if n != hub]
        positions = {hub: (0, 0)}

        radius = max(3.5, 0.45 * math.sqrt(len(connected)))
        for i, node in enumerate(connected):
            angle = 2 * math.pi * i / len(connected)
            positions[node] = (
                radius * math.cos(angle),
                radius * math.sin(angle),
            )
    else:
        positions = nx.spring_layout(
            graph, seed=42, k=2.0 / math.sqrt(count),
            iterations=150, scale=3
        )

    amounts = [
        max(float(d.get("amount", 0)), 0)
        for _, _, d in graph.edges(data=True)
    ]
    min_log = min((math.log1p(a) for a in amounts), default=0)
    max_log = max((math.log1p(a) for a in amounts), default=1)
    log_range = max(max_log - min_log, 1e-9)

    edge_traces = []
    annotations = []

    for source, target, data in graph.edges(data=True):
        x0, y0 = positions[source]
        x1, y1 = positions[target]

        amount = max(float(data.get("amount", 0)), 0)
        fraud = bool(data.get("is_fraud", False))
        color = "#ff4545" if fraud else "#299dff"

        ratio = (math.log1p(amount) - min_log) / log_range
        width = 1.2 + ratio * 1.8

        edge_traces.append(go.Scatter(
            x=[x0, x1, None],
            y=[y0, y1, None],
            mode="lines",
            line=dict(color=color, width=width),
            hoverinfo="text",
            text=(
                f"{source} ? {target}<br>"
                f"Amount: ?{amount:,.2f}<br>"
                f"Type: {data.get('transaction_type', 'Unknown')}<br>"
                f"Fraud-labelled: {'Yes' if fraud else 'No'}"
            ),
            showlegend=False,
        ))

        annotations.append(dict(
            x=x0 + 0.82 * (x1 - x0),
            y=y0 + 0.82 * (y1 - y0),
            ax=x0 + 0.68 * (x1 - x0),
            ay=y0 + 0.68 * (y1 - y0),
            xref="x", yref="y", axref="x", ayref="y",
            text="",
            showarrow=True,
            arrowhead=2,
            arrowsize=0.8,
            arrowwidth=max(1, width * 0.65),
            arrowcolor=color,
        ))

    node_x, node_y, node_colors, node_sizes = [], [], [], []
    node_labels, node_hover = [], []

    for node, attributes in graph.nodes(data=True):
        x, y = positions[node]
        investigated = attributes.get("node_type") == "investigated"

        node_x.append(x)
        node_y.append(y)
        node_colors.append("#f5b942" if investigated else "#299dff")
        node_sizes.append(32 if investigated else 22)
        node_labels.append(node if investigated else "")
        node_hover.append(
            f"Account: {node}<br>"
            f"Role: {'Investigated account' if investigated else 'Connected account'}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_labels,
        textposition="bottom center",
        textfont=dict(size=11),
        hovertext=node_hover,
        hoverinfo="text",
        marker=dict(
            size=node_sizes,
            color=node_colors,
            line=dict(color="#ffffff", width=1.2),
        ),
        showlegend=False,
    )

    fig = go.Figure(data=edge_traces + [node_trace])
    fig.update_layout(
        title="Account Transaction Network",
        template="plotly_dark",
        height=700,
        showlegend=False,
        hovermode="closest",
        annotations=annotations,
        margin=dict(l=30, r=30, t=60, b=30),
        xaxis=dict(visible=False, showgrid=False, zeroline=False),
        yaxis=dict(
            visible=False, showgrid=False, zeroline=False,
            scaleanchor="x", scaleratio=1
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig

def render():
    st.title("Network Investigation")

    st.markdown(
        "### Account Relationship Analysis\n"
        "Investigate incoming and outgoing account transactions "
        "through an interactive relationship graph."
    )

    st.divider()

    with st.form("network_search_form"):
        account_id = st.text_input(
            "Account ID",
            placeholder="Enter an account ID",
        ).strip()

        col1, col2 = st.columns(2)

        with col1:
            limit = st.selectbox(
                "Transactions per page",
                [10, 25, 50, 100, 200],
                index=2,
            )

        with col2:
            offset = st.number_input(
                "Starting offset",
                min_value=0,
                value=0,
                step=10,
            )

        submitted = st.form_submit_button(
            "Investigate Account",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if not account_id:
            st.warning("Please enter an account ID.")
            return

        with st.spinner("Building account relationship graph..."):
            try:
                result = get_network(
                    account_id,
                    limit=int(limit),
                    offset=int(offset),
                )

                st.session_state["network_result"] = result
                st.session_state["network_account_id"] = account_id

            except APIError as error:
                st.error(str(error))
                return

    result = st.session_state.get("network_result")

    if not result:
        st.info("Enter an account ID to begin investigation.")
        return

    st.divider()

    st.subheader(f"Account: {result['account_id']}")

    metrics = st.columns(4)

    metrics[0].metric(
        "Total Transactions",
        f"{result['total_transactions']:,}",
    )
    metrics[1].metric(
        "Incoming",
        f"{result['incoming_transactions']:,}",
    )
    metrics[2].metric(
        "Outgoing",
        f"{result['outgoing_transactions']:,}",
    )
    metrics[3].metric(
        "Fraud-labelled",
        f"{result['fraud_transactions']:,}",
    )

    st.divider()

    st.subheader("Transaction Network")

    graph_data = result.get("graph", {})

    if graph_data.get("nodes"):
        figure = create_network_figure(graph_data)

        st.plotly_chart(
            figure,
            use_container_width=True,
            config={"displaylogo": False},
        )

        st.caption(
            "Gold: investigated account | Blue: connected account | "
            "Red edge: fraud-labelled transaction | "
            "Blue edge: legitimate-labelled transaction."
        )
    else:
        st.info("No graph connections available for this page.")

    st.divider()

    st.subheader("Connected Transactions")

    connections = result.get("connections", [])

    if connections:
        st.dataframe(
            connections,
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        f"Showing {result['returned_transactions']} of "
        f"{result['total_transactions']} transactions. "
        f"Offset: {result['offset']}."
    )


if __name__ == "__main__":
    render()
