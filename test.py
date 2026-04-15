"""
test.py — Retrieve the Client ID (Application ID) of a published Foundry agent's identity.

When you publish a Foundry agent, it gets a distinct Entra agent identity
(service principal). This script finds that identity's Application (Client) ID
so you can use it as a connected agent in Copilot Studio.

Approach:
  1. Query the Agent Application resource via Azure Resource Manager REST API
     to get the agentIdentityId (service principal object ID).
  2. Query Microsoft Graph to resolve the service principal's appId (Client ID).

Requirements:
  - az login (already authenticated)
  - pip install requests azure-identity
"""
from __future__ import annotations

import json
import sys

import requests
from azure.identity import AzureCliCredential

# ── Configuration — update these values ──────────────────────────────────────
SUBSCRIPTION_ID = "167e4f6e-9d10-40a1-ba89-2daa1fc9114d"        # az account show --query id -o tsv
RESOURCE_GROUP  = "vz-d365-poc-rg"          # resource group containing the Foundry resource
ACCOUNT_NAME    = "vz-d365-poc-foundry"            # Foundry resource (account) name
PROJECT_NAME    = "vz-d365-poc-proj"               # Foundry project name
AGENT_NAME      = "vz-segmentation-websearch-agent"

# If you already published and created an Agent Application, provide its name.
# By default it's often the same as the agent name, but check the portal.
APPLICATION_NAME = AGENT_NAME  # <-- adjust if your app name differs

ARM_API_VERSION = "2025-04-01-preview"  # latest CognitiveServices API version


def get_arm_token() -> str:
    credential = AzureCliCredential()
    return credential.get_token("https://management.azure.com/.default").token


def get_graph_token() -> str:
    credential = AzureCliCredential()
    return credential.get_token("https://graph.microsoft.com/.default").token


# ── Step 1: Get Agent Application resource (contains agent identity info) ────
def get_agent_application(token: str) -> dict:
    url = (
        f"https://management.azure.com/subscriptions/{SUBSCRIPTION_ID}"
        f"/resourceGroups/{RESOURCE_GROUP}"
        f"/providers/Microsoft.CognitiveServices/accounts/{ACCOUNT_NAME}"
        f"/projects/{PROJECT_NAME}"
        f"/applications/{APPLICATION_NAME}"
        f"?api-version={ARM_API_VERSION}"
    )
    resp = requests.get(url, headers={"Authorization": f"Bearer {token}"})
    if not resp.ok:
        print(f"ERROR getting agent application: {resp.status_code}")
        print(resp.text)
        sys.exit(1)
    return resp.json()


# ── Step 2: Get the project resource to find shared agent identity ───────────
def get_project_resource(token: str) -> dict:
    url = (
        f"https://management.azure.com/subscriptions/{SUBSCRIPTION_ID}"
        f"/resourceGroups/{RESOURCE_GROUP}"
        f"/providers/Microsoft.CognitiveServices/accounts/{ACCOUNT_NAME}"
        f"/projects/{PROJECT_NAME}"
        f"?api-version={ARM_API_VERSION}"
    )
    resp = requests.get(url, headers={"Authorization": f"Bearer {token}"})
    if not resp.ok:
        print(f"ERROR getting project resource: {resp.status_code}")
        print(resp.text)
        sys.exit(1)
    return resp.json()


# ── Step 3: Look up service principal by object ID in Microsoft Graph ────────
def get_sp_by_object_id(token: str, sp_object_id: str) -> dict | None:
    url = f"https://graph.microsoft.com/v1.0/servicePrincipals/{sp_object_id}"
    resp = requests.get(url, headers={"Authorization": f"Bearer {token}"})
    if resp.ok:
        return resp.json()
    return None


# ── Step 4: Search by display name if object ID approach fails ───────────────
def search_sp_by_display_name(token: str, display_name: str) -> list[dict]:
    url = (
        f"https://graph.microsoft.com/v1.0/servicePrincipals"
        f"?$filter=displayName eq '{display_name}'"
        f"&$select=id,appId,displayName,servicePrincipalType"
    )
    resp = requests.get(url, headers={"Authorization": f"Bearer {token}"})
    if resp.ok:
        return resp.json().get("value", [])
    print(f"  Graph search error: {resp.status_code} - {resp.text}")
    return []


def main() -> None:
    print("=" * 70)
    print("Retrieving Client ID for published Foundry agent identity")
    print("=" * 70)

    # ── ARM: Get agent application details ───────────────────────────────
    print("\n[1] Fetching Agent Application resource from ARM...")
    arm_token = get_arm_token()
    app_data = get_agent_application(arm_token)

    print(f"    Application name: {app_data.get('name')}")
    print(f"    Full JSON (identity-related fields):")
    props = app_data.get("properties", {})
    identity = app_data.get("identity", {})
    print(json.dumps({"identity": identity, "properties.agents": props.get("agents")}, indent=2))

    # Try to extract agentIdentityId from the application properties
    agent_identity_id = None
    agents_list = props.get("agents", [])
    for a in agents_list:
        aid = a.get("agentIdentityId") or a.get("identityId")
        if aid:
            agent_identity_id = aid
            break

    # Also check the identity block
    if not agent_identity_id and identity:
        agent_identity_id = identity.get("principalId")

    # ── ARM: Also check the project for shared identity ──────────────────
    print("\n[2] Fetching Project resource from ARM...")
    project_data = get_project_resource(arm_token)
    project_props = project_data.get("properties", {})
    project_identity = project_data.get("identity", {})
    print(f"    Project identity principalId: {project_identity.get('principalId')}")

    # ── Graph: Resolve service principal → appId (Client ID) ─────────────
    print("\n[3] Querying Microsoft Graph for the agent's service principal...")
    graph_token = get_graph_token()

    # Strategy A: Use the agentIdentityId if we found it
    if agent_identity_id:
        print(f"    Looking up service principal by object ID: {agent_identity_id}")
        sp = get_sp_by_object_id(graph_token, agent_identity_id)
        if sp:
            print(f"\n    ✅ FOUND — Client (Application) ID: {sp['appId']}")
            print(f"       Display Name: {sp.get('displayName')}")
            print(f"       SP Object ID: {sp.get('id')}")
            print(f"       Type: {sp.get('servicePrincipalType')}")
            print(f"\n    Use this Client ID in Copilot Studio as the connected agent ID.")
            return

    # Strategy B: Search by the naming convention Foundry uses
    sp_display_name = (
        f"{ACCOUNT_NAME}-{PROJECT_NAME}-{AGENT_NAME}-AgentIdentity"
    )
    print(f"    Searching by display name: {sp_display_name}")
    results = search_sp_by_display_name(graph_token, sp_display_name)

    if not results:
        # Try without "-AgentIdentity" suffix
        alt_name = f"{ACCOUNT_NAME}-{PROJECT_NAME}-{AGENT_NAME}"
        print(f"    Trying alternate name: {alt_name}")
        results = search_sp_by_display_name(graph_token, alt_name)

    if results:
        for sp in results:
            print(f"\n    ✅ FOUND — Client (Application) ID: {sp['appId']}")
            print(f"       Display Name: {sp.get('displayName')}")
            print(f"       SP Object ID: {sp.get('id')}")
            print(f"       Type: {sp.get('servicePrincipalType')}")
        print(f"\n    Use the Client ID above in Copilot Studio as the connected agent ID.")
    else:
        print("\n    ❌ Could not find the service principal.")
        print("    Manual steps:")
        print("    1. Go to Azure Portal → your Agent Application resource → JSON View")
        print("       Copy the agentIdentityId value.")
        print("    2. Go to Entra Admin Center → Agent Identities tab")
        print(f"       Search for: {sp_display_name}")
        print("       The 'Application (client) ID' column has the value you need.")

    # ── Summary: Copilot Studio integration info ─────────────────────────
    print("\n" + "=" * 70)
    print("COPILOT STUDIO CONNECTED AGENT SETUP")
    print("=" * 70)
    print(f"""
To use this Foundry agent as a connected agent in Copilot Studio:

1. Ensure the agent is published as an Agent Application in Foundry.
   Endpoint: https://{ACCOUNT_NAME}.services.ai.azure.com/api/projects/{PROJECT_NAME}/applications/{APPLICATION_NAME}/protocols/openai

2. In Copilot Studio, add a "Connected Agent" action:
   - Use the Client (Application) ID found above.
   - The published agent uses Activity Protocol or Responses API protocol.

3. Grant the Copilot Studio service principal the "Azure AI User" role
   on the Agent Application resource so it can invoke your agent.

4. If your Foundry agent uses tools with agent identity auth, ensure
   the published agent identity has RBAC on downstream resources.
""")


if __name__ == "__main__":
    main()