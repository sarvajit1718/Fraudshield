
import math

import networkx as nx
import plotly.graph_objects as go
import streamlit as st

from services.api_client import APIError, get_network

# ---------------------------------------------------------
# GRAPH GENERATION
# ---------------------------------------------------------

def create_network_figure(graph_data: dict) -> go.Figure:
    graph = nx.MultiDiGraph()

    for node in graph_data.get("nodes", []):
        graph.add_node(node["id"], node_type=node["type"])

    for edge in graph_data.get("edges", []):
        graph.add_edge(edge["source"], edge["target"], **edge)

    if not graph.nodes:
        return go.Figure()

    count = len(graph.nodes)

    investigated_nodes = [
        node
        for node, attributes in graph.nodes(data=True)
        if attributes.get("node_type") == "investigated"
    ]

    if count == 1:
        positions = {next(iter(graph.nodes)): (0, 0)}

    elif len(investigated_nodes) == 1:
        hub = investigated_nodes[0]
        connected = [node for node in graph.nodes if node != hub]

        positions = {hub: (0, 0)}
        radius = max(3.5, 0.45 * math.sqrt(len(connected)))

        for index, node in enumerate(connected):
            angle = 2 * math.pi * index / len(connected)
            positions[node] = (
                radius * math.cos(angle),
                radius * math.sin(angle),
            )

    else:
        positions = nx.spring_layout(
            graph,
            seed=42,
            k=2.0 / math.sqrt(count),
            iterations=150,
            scale=3,
        )

    amounts = [
        max(float(data.get("amount", 0)), 0)
        for _, _, data in graph.edges(data=True)
    ]

    min_log = min((math.log1p(amount) for amount in amounts), default=0)
    max_log = max((math.log1p(amount) for amount in amounts), default=1)
    log_range = max(max_log - min_log, 1e-9)

    edge_traces = []
    annotations = []

    for source, target, data in graph.edges(data=True):
        x0, y0 = positions[source]
        x1, y1 = positions[target]

        amount = max(float(data.get("amount", 0)), 0)
        transaction_count = int(data.get("transaction_count", 1))
        fraud_count = int(data.get("fraud_count", 0))

        if fraud_count == 0:
            color = "#299dff"
        elif fraud_count >= transaction_count:
            color = "#ff4545"
        else:
            color = "#f5b942"

        ratio = (math.log1p(amount) - min_log) / log_range
        width = 1.2 + ratio * 1.8

        edge_traces.append(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(color=color, width=width),
                hoverinfo="text",
                text=(
                    f"{source} → {target}<br>"
                    f"Amount: ₹{amount:,.2f}<br>"
                    f"Type: {data.get('transaction_type', 'Unknown')}<br>"
                    f"Transactions: {transaction_count}<br>"
                    f"Fraud-labelled: {fraud_count}"
                ),
                showlegend=False,
            )
        )

        annotations.append(
            dict(
                x=x0 + 0.82 * (x1 - x0),
                y=y0 + 0.82 * (y1 - y0),
                ax=x0 + 0.68 * (x1 - x0),
                ay=y0 + 0.68 * (y1 - y0),
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                text="",
                showarrow=True,
                arrowhead=2,
                arrowsize=0.8,
                arrowwidth=max(1, width * 0.65),
                arrowcolor=color,
            )
        )

    node_x = []
    node_y = []
    node_colors = []
    node_sizes = []
    node_labels = []
    node_hover = []

    for node, attributes in graph.nodes(data=True):
        x, y = positions[node]
        is_investigated = attributes.get("node_type") == "investigated"

        node_x.append(x)
        node_y.append(y)
        node_colors.append("#f5b942" if is_investigated else "#299dff")
        node_sizes.append(32 if is_investigated else 22)
        node_labels.append(node if is_investigated else "")

        node_hover.append(
            f"Account: {node}<br>"
            f"Role: {'Investigated account' if is_investigated else 'Connected account'}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_labels,
        textposition="bottom center",
        textfont=dict(size=11, color="#F1F5F9"),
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
        title=dict(
            text="Account Transaction Network",
            font=dict(size=19, color="#F1F5F9"),
            x=0.02,
        ),
        template="plotly_dark",
        height=650,
        showlegend=False,
        hovermode="closest",
        annotations=annotations,
        margin=dict(l=30, r=30, t=65, b=30),
        xaxis=dict(
            visible=False,
            showgrid=False,
            zeroline=False,
        ),
        yaxis=dict(
            visible=False,
            showgrid=False,
            zeroline=False,
            scaleanchor="x",
            scaleratio=1,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    return fig

# ---------------------------------------------------------
# PAGE HEADER
# ---------------------------------------------------------

def render_header():
    st.title("Network Investigation")

    st.caption(
        "FINANCIAL INTELLIGENCE / ACCOUNT RELATIONSHIP ANALYSIS"
    )

    st.markdown(
        "Explore account connections, transaction flows and "
        "fraud-labelled relationships through an interactive network."
    )

    st.divider()

# ---------------------------------------------------------
# SEARCH PANEL
# ---------------------------------------------------------

def render_search():
    st.subheader("Investigate an Account")

    st.caption(
        "Enter an account identifier to retrieve its transaction network."
    )

    with st.form("network_search_form"):
        account_id = st.text_input(
            "Account ID",
            placeholder="e.g. C123456789",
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
            width="stretch",
        )

    if submitted:
        if not account_id:
            st.warning("Please enter an account ID.")
            return

        st.session_state.pop("network_result", None)
        st.session_state.pop("network_account_id", None)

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

    return st.session_state.get("network_result")

# ---------------------------------------------------------
# ACCOUNT SUMMARY
# ---------------------------------------------------------

def render_summary(result: dict):
    st.subheader("Account Overview")

    st.markdown(
        f"**Investigated account:** `{result['account_id']}`"
    )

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

# ---------------------------------------------------------
# NETWORK GRAPH
# ---------------------------------------------------------

def render_graph(result: dict):
    st.subheader("Transaction Network")

    graph_data = result.get("graph", {})

    if not graph_data.get("nodes"):
        st.info("No graph connections available for this page.")
        return

    figure = create_network_figure(graph_data)

    st.plotly_chart(
        figure,
        width="stretch",
        config={
            "displaylogo": False,
            "scrollZoom": True,
        },
    )

    # Graph legend
    legend1, legend2, legend3 = st.columns(3)

    with legend1:
        st.markdown(
            '<span style="color:#299dff;">●</span> '
            'No fraud-labelled transactions',
            unsafe_allow_html=True,
        )

    with legend2:
        st.markdown(
            '<span style="color:#f5b942;">●</span> '
            'Mixed relationship',
            unsafe_allow_html=True,
        )

    with legend3:
        st.markdown(
            '<span style="color:#ff4545;">●</span> '
            'All transactions fraud-labelled',
            unsafe_allow_html=True,
        )

    st.caption(
        "Gold node: investigated account | "
        "Blue node: connected account. "
        "Hover over nodes and edges for transaction details."
    )

    st.caption(
        f"Graph scope: {result.get('graph_representation', 'Partial paginated account network')}."
    )

# ---------------------------------------------------------
# TRANSACTION DETAILS
# ---------------------------------------------------------

def render_connections(result: dict):
    st.subheader("Connected Transactions")

    connections = result.get("connections", [])

    if not connections:
        st.info("No connected transactions available.")
        return

    st.dataframe(
        connections,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        f"Showing {result['returned_transactions']:,} of "
        f"{result['total_transactions']:,} transactions. "
        f"Offset: {result['offset']:,}."
    )

# ---------------------------------------------------------
# MAIN PAGE
# ---------------------------------------------------------

def render():
    render_header()

    result = render_search()

    if not result:
        st.info(
            "Enter an account ID above to begin a network investigation."
        )
        return

    st.divider()

    render_summary(result)

    st.divider()

    render_graph(result)

    st.divider()

    render_connections(result)

if __name__ == "__main__":
    render()