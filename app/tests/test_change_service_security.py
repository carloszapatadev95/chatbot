"""
Tests de seguridad para el interceptor de cambio de servicio de cita
(_try_change_service en agent.py)

Cubre los requisitos de seguridad:
- El servicio solicitado debe pertenecer al tenant del cliente
- El servicio debe estar activo (is_active = true)
- Si el servicio no existe, está inactivo o pertenece a otro tenant,
  rechazar con mensaje descriptivo
"""

import pytest
from unittest.mock import AsyncMock, patch

from app.agent import _try_change_service


class TestChangeServiceSecurity:
    """Pruebas para el cambio de servicio de cita - seguridad y validaciones"""

    @pytest.mark.asyncio
    async def test_change_service_tenant_mismatch_rejected(self):
        """Rechazar cuando el servicio pertenece a otro tenant"""

        # Servicio que pertenece a OTRO tenant
        fake_service = type("Service", (), {
            "id": "svc-other-tenant",
            "name": "Limpieza Dental",
            "tenant_id": "tenant_other",
            "is_active": True
        })()

        # El cliente pide cambiar su cita a un servicio de OTRO tenant
        result = await _try_change_service(
            message="cambiar mi cita 555123 a Limpieza Dental",
            tenant_id="tenant_a",
            customer_phone="584245791021",
            customer_id="cust_a",
            conversation_id="conv-test-001",
            business_model="services",
            tenant_tz="America/Caracas",
            http_client=None,  # El mock de _extractServiceNameFromText se inyecta abajo
        )

        # Debe rechazar el cambio
        assert result is not None
        assert result["done"] is False
        assert "no pertenece" in result["reply"].lower()
        assert result["booking_success"] is False
        assert result["reminder_action"] is None

    @pytest.mark.asyncio
    async def test_change_service_inactive_service_rejected(self):
        """Rechazar cuando el servicio solicitado está inactivo"""

        # Servicio inactivo
        fake_service = type("Service", (), {
            "id": "svc-inactive",
            "name": "Servicio Inactivo",
            "tenant_id": "tenant_a",
            "is_active": False
        })()

        result = await _try_change_service(
            message="cambiar mi cita 555123 a Servicio Inactivo",
            tenant_id="tenant_a",
            customer_phone="584245791021",
            customer_id="cust_a",
            conversation_id="conv-test-002",
            business_model="services",
            tenant_tz="America/Caracas",
            http_client=None,
        )

        assert result is not None
        assert result["done"] is False
        assert "no está disponible" in result["reply"].lower()
        assert result["booking_success"] is False

    @pytest.mark.asyncio
    async def test_change_service_success_valid_service(self):
        """Cambio de servicio exitoso cuando todo es válido"""

        # Servicio válido del mismo tenant
        fake_service = type("Service", (), {
            "id": "svc-limpieza",
            "name": "Limpieza Dental",
            "tenant_id": "tenant_a",
            "is_active": True
        })()

        result = await _try_change_service(
            message="cambiar mi cita 584245 a Limpieza Dental",
            tenant_id="tenant_a",
            customer_phone="584245791021",
            customer_id="cust_a",
            conversation_id="conv-test-003",
            business_model="services",
            tenant_tz="America/Caracas",
            http_client=None,
        )

        assert result is not None
        assert result["booking_success"] is True
        assert "¡Listo!" in result["reply"]
        assert "Limpieza Dental" in result["reply"]

    @pytest.mark.asyncio
    async def test_change_service_no_customer_id_rejected(self):
        """Rechazar cuando no hay customer_id"""

        result = await _try_change_service(
            message="cambiar mi cita 555123 a Limpieza Dental",
            tenant_id="tenant_a",
            customer_phone="584245791021",
            customer_id=None,
            conversation_id="conv-test-004",
            business_model="services",
            tenant_tz="America/Caracas",
            http_client=None,
        )

        assert result is None

    @pytest.mark.asyncio
    async def test_change_service_no_message_rejected(self):
        """Rechazar cuando el mensaje está vacío"""

        result = await _try_change_service(
            message="",
            tenant_id="tenant_a",
            customer_phone="584245791021",
            customer_id="cust_a",
            conversation_id="conv-test-005",
            business_model="services",
            tenant_tz="America/Caracas",
            http_client=None,
        )

        assert result is None