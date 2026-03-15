"""Unit tests for Memory Relationships feature."""

import pytest
from unittest.mock import Mock
from codegrok_mcp.indexing.memory_retriever import MemoryRetriever
from codegrok_mcp.core.models import Memory, MemoryType


class TestMemoryRelationships:
    """Tests for memory relationships (related_to and supersedes)."""

    @pytest.fixture
    def mock_embedding_service(self):
        """Create mock embedding service."""
        service = Mock()
        service.embed.return_value = [0.1] * 768
        service.embed_batch.return_value = [[0.1] * 768]
        return service

    @pytest.fixture
    def retriever(self, tmp_path, mock_embedding_service):
        """Create MemoryRetriever with mocked dependencies."""
        return MemoryRetriever(
            project_path=str(tmp_path),
            persist_path=str(tmp_path / "chroma"),
            embedding_service=mock_embedding_service,
            verbose=False
        )

    # ==========================================================================
    # related_to Tests
    # ==========================================================================

    def test_remember_with_related_to_memory_ids(self, retriever):
        """Test storing a memory with related_to memory IDs."""
        # Create first memory
        memory1 = retriever.remember(
            content="Initial auth decision",
            memory_type="decision",
            tags=["auth"]
        )

        # Create second memory related to first
        memory2 = retriever.remember(
            content="Follow-up auth implementation",
            memory_type="note",
            related_to=[memory1.id]
        )

        assert memory2.related_to == [memory1.id]

    def test_remember_with_related_to_symbol_names(self, retriever):
        """Test storing a memory with related_to symbol names."""
        memory = retriever.remember(
            content="UserAuth class handles login flow",
            memory_type="note",
            related_to=["UserAuth", "login", "authenticate"]
        )

        assert len(memory.related_to) == 3
        assert "UserAuth" in memory.related_to
        assert "login" in memory.related_to
        assert "authenticate" in memory.related_to

    def test_remember_with_mixed_related_to(self, retriever):
        """Test storing a memory with both memory IDs and symbol names."""
        memory1 = retriever.remember(
            content="Auth decision",
            memory_type="decision"
        )

        memory2 = retriever.remember(
            content="Implementation note",
            memory_type="note",
            related_to=[memory1.id, "UserAuth", "LoginHandler"]
        )

        assert len(memory2.related_to) == 3
        assert memory1.id in memory2.related_to
        assert "UserAuth" in memory2.related_to

    def test_recall_includes_related_to_field(self, retriever):
        """Test that recall returns related_to in results."""
        memory1 = retriever.remember(
            content="First memory",
            memory_type="note"
        )

        memory2 = retriever.remember(
            content="Related memory",
            memory_type="note",
            related_to=[memory1.id, "Symbol1"]
        )

        results = retriever.recall(query="memory", n_results=10)

        # Find the related memory in results
        related_result = None
        for r in results:
            if r['content'] == "Related memory":
                related_result = r
                break

        assert related_result is not None
        assert 'related_to' in related_result
        assert len(related_result['related_to']) == 2

    def test_remember_with_empty_related_to(self, retriever):
        """Test storing a memory with empty related_to list."""
        memory = retriever.remember(
            content="Memory without relationships",
            memory_type="note",
            related_to=[]
        )

        assert memory.related_to == []

    def test_remember_without_related_to(self, retriever):
        """Test storing a memory without related_to parameter."""
        memory = retriever.remember(
            content="Memory with default related_to",
            memory_type="note"
        )

        assert memory.related_to == []

    def test_related_to_validation_nonexistent_id(self, retriever, capsys):
        """Test that nonexistent memory IDs are warned about but don't fail."""
        # Should log warning but not crash
        memory = retriever.remember(
            content="Memory with invalid reference",
            memory_type="note",
            related_to=["00000000-0000-0000-0000-000000000000"]
        )

        # Memory should still be created
        assert memory.id is not None
        assert len(memory.related_to) == 1

    def test_related_to_validation_symbol_names_no_warning(self, retriever):
        """Test that symbol names don't trigger validation warnings."""
        # Symbol names (non-UUID format) should not trigger warnings
        memory = retriever.remember(
            content="Memory with symbol names",
            memory_type="note",
            related_to=["MyClass", "my_function"]
        )

        assert len(memory.related_to) == 2

    # ==========================================================================
    # supersedes Tests
    # ==========================================================================

    def test_remember_with_supersedes(self, retriever):
        """Test storing a memory that supersedes another."""
        # Create original memory
        memory1 = retriever.remember(
            content="Old decision: use SQLite",
            memory_type="decision",
            tags=["database"]
        )

        # Create new memory that supersedes it
        memory2 = retriever.remember(
            content="New decision: use PostgreSQL",
            memory_type="decision",
            tags=["database"],
            supersedes=memory1.id
        )

        assert memory2.supersedes == memory1.id

    def test_superseded_memory_marked(self, retriever):
        """Test that superseded memory is marked as superseded."""
        # Create original memory
        memory1 = retriever.remember(
            content="Original decision",
            memory_type="decision"
        )

        # Create superseding memory
        memory2 = retriever.remember(
            content="Updated decision",
            memory_type="decision",
            supersedes=memory1.id
        )

        # Recall with include_superseded=True to find the old one
        results = retriever.recall(
            query="decision",
            include_superseded=True,
            n_results=10
        )

        # Find the superseded memory
        superseded_result = None
        for r in results:
            if r['content'] == "Original decision":
                superseded_result = r
                break

        assert superseded_result is not None
        assert superseded_result.get('is_superseded') is True
        assert superseded_result.get('superseded_by') == memory2.id

    def test_recall_excludes_superseded_by_default(self, retriever):
        """Test that recall excludes superseded memories by default."""
        # Create original memory
        memory1 = retriever.remember(
            content="Superseded memory",
            memory_type="decision"
        )

        # Supersede it
        memory2 = retriever.remember(
            content="Current memory",
            memory_type="decision",
            supersedes=memory1.id
        )

        # Recall without include_superseded (default=False)
        results = retriever.recall(query="memory", n_results=10)

        # Should only find current memory, not superseded one
        contents = [r['content'] for r in results]
        assert "Current memory" in contents
        assert "Superseded memory" not in contents

    def test_recall_includes_superseded_when_requested(self, retriever):
        """Test that recall includes superseded memories when requested."""
        # Create original memory
        memory1 = retriever.remember(
            content="Old memory",
            memory_type="decision"
        )

        # Supersede it
        memory2 = retriever.remember(
            content="New memory",
            memory_type="decision",
            supersedes=memory1.id
        )

        # Recall with include_superseded=True
        results = retriever.recall(
            query="memory",
            include_superseded=True,
            n_results=10
        )

        # Should find both memories
        contents = [r['content'] for r in results]
        assert "New memory" in contents
        assert "Old memory" in contents

    def test_remember_without_supersedes(self, retriever):
        """Test storing a memory without supersedes parameter."""
        memory = retriever.remember(
            content="Memory without supersedes",
            memory_type="note"
        )

        assert memory.supersedes is None

    def test_supersedes_validation_nonexistent_id(self, retriever):
        """Test that superseding nonexistent ID is warned but doesn't fail."""
        # Should log warning but not crash
        memory = retriever.remember(
            content="Memory superseding nonexistent",
            memory_type="decision",
            supersedes="00000000-0000-0000-0000-000000000000"
        )

        # Memory should still be created
        assert memory.id is not None
        assert memory.supersedes == "00000000-0000-0000-0000-000000000000"

    def test_recall_supersedes_field_in_results(self, retriever):
        """Test that recall includes supersedes field in results."""
        memory1 = retriever.remember(
            content="First decision",
            memory_type="decision"
        )

        memory2 = retriever.remember(
            content="Second decision",
            memory_type="decision",
            supersedes=memory1.id
        )

        results = retriever.recall(query="decision", n_results=10)

        # Find second decision in results
        result = None
        for r in results:
            if r['content'] == "Second decision":
                result = r
                break

        assert result is not None
        assert 'supersedes' in result
        assert result['supersedes'] == memory1.id

    # ==========================================================================
    # Combined Tests (related_to + supersedes)
    # ==========================================================================

    def test_remember_with_both_relationships(self, retriever):
        """Test storing a memory with both related_to and supersedes."""
        memory1 = retriever.remember(
            content="Old auth approach",
            memory_type="decision"
        )

        memory2 = retriever.remember(
            content="Current auth approach",
            memory_type="decision",
            related_to=["UserAuth", "AuthService"],
            supersedes=memory1.id
        )

        assert memory2.supersedes == memory1.id
        assert len(memory2.related_to) == 2

    def test_recall_returns_all_relationship_fields(self, retriever):
        """Test that recall returns all relationship fields."""
        memory1 = retriever.remember(
            content="Original",
            memory_type="decision"
        )

        memory2 = retriever.remember(
            content="Updated with relationships",
            memory_type="decision",
            related_to=["Symbol1", "Symbol2"],
            supersedes=memory1.id
        )

        results = retriever.recall(query="relationships", n_results=10)

        result = None
        for r in results:
            if r['content'] == "Updated with relationships":
                result = r
                break

        assert result is not None
        assert 'related_to' in result
        assert 'supersedes' in result
        assert len(result['related_to']) == 2
        assert result['supersedes'] == memory1.id

    def test_memory_chain_supersedes(self, retriever):
        """Test a chain of superseding memories."""
        memory1 = retriever.remember(
            content="Version 1",
            memory_type="decision"
        )

        memory2 = retriever.remember(
            content="Version 2",
            memory_type="decision",
            supersedes=memory1.id
        )

        memory3 = retriever.remember(
            content="Version 3",
            memory_type="decision",
            supersedes=memory2.id
        )

        # Only version 3 should be returned by default
        results = retriever.recall(query="version", n_results=10)
        contents = [r['content'] for r in results]

        assert "Version 3" in contents
        assert "Version 2" not in contents
        assert "Version 1" not in contents

        # All versions should be returned with include_superseded
        all_results = retriever.recall(
            query="version",
            include_superseded=True,
            n_results=10
        )
        all_contents = [r['content'] for r in all_results]

        assert "Version 3" in all_contents
        assert "Version 2" in all_contents
        assert "Version 1" in all_contents

    # ==========================================================================
    # Memory Model Tests
    # ==========================================================================

    def test_memory_model_with_relationships(self):
        """Test Memory model with relationship fields."""
        memory = Memory(
            id="test-123",
            content="Test content",
            memory_type=MemoryType.DECISION,
            project="/test",
            related_to=["Symbol1", "memory-id-456"],
            supersedes="old-memory-id"
        )

        assert memory.related_to == ["Symbol1", "memory-id-456"]
        assert memory.supersedes == "old-memory-id"

    def test_memory_model_default_relationships(self):
        """Test Memory model with default relationship values."""
        memory = Memory(
            id="test-456",
            content="Test content",
            memory_type=MemoryType.NOTE,
            project="/test"
        )

        assert memory.related_to == []
        assert memory.supersedes is None

    def test_memory_to_dict_includes_relationships(self):
        """Test that to_dict includes relationship fields."""
        memory = Memory(
            id="test-789",
            content="Test",
            memory_type=MemoryType.STATUS,
            project="/test",
            related_to=["A", "B"],
            supersedes="old-id"
        )

        data = memory.to_dict()

        assert 'related_to' in data
        assert 'supersedes' in data
        assert data['related_to'] == ["A", "B"]
        assert data['supersedes'] == "old-id"

    def test_memory_from_dict_with_relationships(self):
        """Test creating Memory from dict with relationships."""
        data = {
            'id': 'test-abc',
            'content': 'Test content',
            'memory_type': 'decision',
            'project': '/test',
            'related_to': ['Symbol1', 'Symbol2'],
            'supersedes': 'old-id-123',
            'tags': [],
            'created_at': '2024-01-01T00:00:00',
            'accessed_at': '2024-01-01T00:00:00',
            'ttl': 'permanent',
            'source': 'user',
            'metadata': {}
        }

        memory = Memory.from_dict(data)

        assert memory.related_to == ['Symbol1', 'Symbol2']
        assert memory.supersedes == 'old-id-123'

    def test_memory_serialization_roundtrip_with_relationships(self):
        """Test full serialization roundtrip with relationships."""
        original = Memory(
            id="roundtrip-test",
            content="Roundtrip content",
            memory_type=MemoryType.PREFERENCE,
            project="/roundtrip",
            related_to=["SymA", "SymB", "SymC"],
            supersedes="previous-memory",
            tags=["tag1", "tag2"]
        )

        data = original.to_dict()
        restored = Memory.from_dict(data)

        assert restored.id == original.id
        assert restored.content == original.content
        assert restored.related_to == original.related_to
        assert restored.supersedes == original.supersedes
        assert restored.tags == original.tags

    # ==========================================================================
    # Edge Cases and Error Handling
    # ==========================================================================

    def test_related_to_with_none_value(self, retriever):
        """Test that None for related_to is handled correctly."""
        memory = retriever.remember(
            content="Test memory",
            memory_type="note",
            related_to=None
        )

        assert memory.related_to == []

    def test_supersedes_with_none_value(self, retriever):
        """Test that None for supersedes is handled correctly."""
        memory = retriever.remember(
            content="Test memory",
            memory_type="note",
            supersedes=None
        )

        assert memory.supersedes is None

    def test_recall_empty_related_to_field(self, retriever):
        """Test that recall handles empty related_to field correctly."""
        memory = retriever.remember(
            content="Memory without relationships",
            memory_type="note"
        )

        results = retriever.recall(query="relationships", n_results=10)

        if results:
            result = results[0]
            assert 'related_to' in result
            assert result['related_to'] == []

    def test_recall_empty_supersedes_field(self, retriever):
        """Test that recall handles empty supersedes field correctly."""
        memory = retriever.remember(
            content="Memory without supersedes",
            memory_type="note"
        )

        results = retriever.recall(query="supersedes", n_results=10)

        if results:
            result = results[0]
            assert 'supersedes' in result
            assert result['supersedes'] is None

    def test_stats_unchanged_by_relationships(self, retriever):
        """Test that adding relationships doesn't break stats."""
        retriever.remember(
            content="Memory 1",
            memory_type="note",
            related_to=["A", "B"]
        )
        retriever.remember(
            content="Memory 2",
            memory_type="decision",
            supersedes="fake-id"
        )

        stats = retriever.get_stats()

        assert stats['total_memories'] == 2
        assert 'by_type' in stats

    def test_forget_preserves_relationship_integrity(self, retriever):
        """Test that forgetting a memory doesn't break references."""
        memory1 = retriever.remember(
            content="Referenced memory",
            memory_type="decision"
        )

        memory2 = retriever.remember(
            content="Memory with reference",
            memory_type="note",
            related_to=[memory1.id]
        )

        # Delete the referenced memory
        retriever.forget(memory_id=memory1.id)

        # Memory2 should still exist with its reference intact
        results = retriever.recall(query="reference", n_results=10)

        assert len(results) > 0
        result = results[0]
        assert memory1.id in result['related_to']

    def test_cleanup_expired_preserves_relationships(self, retriever):
        """Test that cleanup doesn't break relationships."""
        memory1 = retriever.remember(
            content="Session memory",
            memory_type="note",
            ttl="session"
        )

        memory2 = retriever.remember(
            content="Permanent memory",
            memory_type="note",
            ttl="permanent",
            related_to=[memory1.id],
            supersedes="fake-id"
        )

        retriever.cleanup_expired()

        # Memory2 should still exist with relationships intact
        stats = retriever.get_stats()
        assert stats['total_memories'] >= 1

    def test_verbose_logging_with_relationships(self, tmp_path, mock_embedding_service, capsys):
        """Test verbose logging includes relationship info."""
        retriever = MemoryRetriever(
            project_path=str(tmp_path),
            persist_path=str(tmp_path / "chroma"),
            embedding_service=mock_embedding_service,
            verbose=True
        )

        memory1 = retriever.remember(
            content="First memory",
            memory_type="decision"
        )

        retriever.remember(
            content="Second memory",
            memory_type="decision",
            related_to=["Symbol1"],
            supersedes=memory1.id
        )

        captured = capsys.readouterr()
        assert "[Memory]" in captured.out
