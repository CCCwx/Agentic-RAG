import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
import os
from dotenv import load_dotenv

load_dotenv()

async def setup_bright_data_tools():
    """
    Configure Bright Data MCP client and create LangChain-compatible tools
    """
    api_key = os.getenv("BRIGHT_DATA_API_KEY")
    if not api_key:
        return []
    allowed = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "HOME",
               "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP", "TMPDIR",
               "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY"}
    env_vars = {k: v for k, v in os.environ.items() if k.upper() in allowed}
    env_vars["API_TOKEN"] = api_key

    try:
        client = MultiServerMCPClient(
            {
                "bright_data": {  
                    "transport": "stdio",
                    "command": "npx",  
                    "args": ["-y", "@brightdata/mcp"], # 参数列表 (-y 自动确认安装，避免阻塞)
                    "env": env_vars
                }
            }
        )
        
        tools = await client.get_tools()
        
        print(f"✅ Connected to Bright Data MCP server")
        print(f"📊 Available tools: {len(tools)}")
        return tools


    except Exception as e:
        print(f"❌ Failed to connect to Bright Data MCP server: {e}")
        return []

if __name__ == "__main__":
    # 需要在 async 环境中运行
    tools = asyncio.run(setup_bright_data_tools())
    for tool in tools:
        print(tool.name)
