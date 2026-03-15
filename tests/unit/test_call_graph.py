"""
Unit tests for call graph functionality in SourceRetriever.
"""
import pytest
import tempfile
from pathlib import Path
from codegrok_mcp.indexing.source_retriever import SourceRetriever
from codegrok_mcp.core.models import Symbol, SymbolType


class TestCallGraphMethods:
    """Test find_callees and find_callers methods."""

    @pytest.fixture
    def sample_python_project(self):
        """Create a temporary Python project with function calls."""
        with tempfile.TemporaryDirectory() as tmpdir:
            project_path = Path(tmpdir)

            # Create a Python file with function calls
            code_file = project_path / "app.py"
            code_file.write_text("""
def authenticate_user(username, password):
    \"\"\"Authenticate a user with credentials.\"\"\"
    validated = validate_credentials(username, password)
    if validated:
        log_success(username)
        create_session(username)
        return True
    else:
        log_failure(username)
        return False

def validate_credentials(username, password):
    \"\"\"Validate username and password.\"\"\"
    user = get_user(username)
    return check_password(user, password)

def get_user(username):
    \"\"\"Retrieve user from database.\"\"\"
    return query_database("SELECT * FROM users WHERE username = ?", username)

def log_success(username):
    \"\"\"Log successful login.\"\"\"
    write_log("INFO", f"User {username} logged in successfully")

def log_failure(username):
    \"\"\"Log failed login.\"\"\"
    write_log("ERROR", f"Failed login attempt for {username}")

def create_session(username):
    \"\"\"Create user session.\"\"\"
    return generate_token(username)
""")

            yield project_path

    @pytest.fixture
    def indexed_retriever(self, sample_python_project):
        """Create an indexed retriever with the sample project."""
        with tempfile.TemporaryDirectory() as persist_dir:
            retriever = SourceRetriever(
                codebase_path=str(sample_python_project),
                persist_path=persist_dir,
                verbose=False
            )
            retriever.index_codebase(file_extensions=[".py"])
            yield retriever

    def test_find_callees_for_function(self, indexed_retriever):
        """Test finding functions called by authenticate_user."""
        result = indexed_retriever.find_callees("authenticate_user")

        assert result["symbol_name"] == "authenticate_user"
        assert result["count"] > 0
        assert "callees" in result
        assert "error" not in result  # Should not have error

        # authenticate_user should call these functions
        callees = result["callees"]
        expected_calls = {"validate_credentials", "log_success", "create_session", "log_failure"}
        found_calls = set(callees)

        # At least some of the expected calls should be found
        assert len(expected_calls & found_calls) >= 2

    def test_find_callees_for_nonexistent_symbol(self, indexed_retriever):
        """Test finding callees for a symbol that doesn't exist."""
        result = indexed_retriever.find_callees("nonexistent_function")

        assert result["symbol_name"] == "nonexistent_function"
        assert result["count"] == 0
        assert "error" in result

    def test_find_callers_for_function(self, indexed_retriever):
        """Test finding functions that call log_success."""
        result = indexed_retriever.find_callers("log_success", max_results=10)

        assert result["symbol_name"] == "log_success"
        assert "callers" in result
        assert "error" not in result  # Should not have error

        # authenticate_user should call log_success
        callers = result["callers"]
        caller_names = [c["name"] for c in callers]

        # Should find authenticate_user as a caller
        assert "authenticate_user" in caller_names

    def test_find_callers_respects_max_results(self, indexed_retriever):
        """Test that find_callers respects max_results parameter."""
        result = indexed_retriever.find_callers("validate_credentials", max_results=1)

        assert result["symbol_name"] == "validate_credentials"
        assert len(result["callers"]) <= 1

    def test_find_callers_for_uncalled_function(self, indexed_retriever):
        """Test finding callers for a function that is never called."""
        # create_session is called, but let's test with a different scenario
        # by searching for a function with no callers
        result = indexed_retriever.find_callers("nonexistent_function", max_results=10)

        assert result["symbol_name"] == "nonexistent_function"
        assert result["count"] == 0

    def test_callees_metadata_structure(self, indexed_retriever):
        """Test that find_callees returns proper metadata structure."""
        result = indexed_retriever.find_callees("authenticate_user")

        # Check metadata structure
        assert "symbol_name" in result
        assert "callees" in result
        assert "count" in result
        assert "source" in result or "error" in result

        if "error" not in result:
            assert "signature" in result
            assert "type" in result

    def test_callers_metadata_structure(self, indexed_retriever):
        """Test that find_callers returns proper metadata structure."""
        result = indexed_retriever.find_callers("log_success")

        # Check metadata structure
        assert "symbol_name" in result
        assert "callers" in result
        assert "count" in result

        if result["count"] > 0:
            caller = result["callers"][0]
            assert "name" in caller
            assert "filepath" in caller
            assert "line" in caller
            assert "signature" in caller
            assert "type" in caller

    def test_find_callees_without_index(self, sample_python_project):
        """Test find_callees when no index is loaded."""
        with tempfile.TemporaryDirectory() as persist_dir:
            retriever = SourceRetriever(
                codebase_path=str(sample_python_project),
                persist_path=persist_dir,
                verbose=False
            )
            # Don't index, just try to find callees
            result = retriever.find_callees("authenticate_user")

            assert "error" in result
            assert result["count"] == 0

    def test_find_callers_without_index(self, sample_python_project):
        """Test find_callers when no index is loaded."""
        with tempfile.TemporaryDirectory() as persist_dir:
            retriever = SourceRetriever(
                codebase_path=str(sample_python_project),
                persist_path=persist_dir,
                verbose=False
            )
            # Don't index, just try to find callers
            result = retriever.find_callers("log_success")

            assert "error" in result
            assert result["count"] == 0
